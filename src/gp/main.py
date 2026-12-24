import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pandas as pd
from numpyro.infer import SVI, TraceEnum_ELBO
from numpyro.infer.autoguide import AutoNormal
from numpyro.optim import Adam
from qbstyles import mpl_style
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# pyrefly: ignore[missing-module-attribute]
from gp import ResGP, rbf_matrix, tanimoto_matrix_vmap

mpl_style(dark=True)
jax.config.update("jax_enable_x64", True)

MAX_RESPONSE_ROWS = 1000
RANDOM_SEED = 42



def load_responses(path:str)-> pd.DataFrame:
    return pd.read_csv(path, sep='\t', low_memory=False)

def load_gene_expression(path:str):
    return pd.read_csv(path, sep='\t', low_memory=False, index_col=0)

def load_drug_meta(path:str):
    return pd.read_csv(path, sep='\t', low_memory=False)


def preprocess_data(responses:pd.DataFrame, expression:pd.DataFrame, drugs:pd.DataFrame):
    scaler = StandardScaler()
    pca = PCA(n_components=20)
    responses = responses[responses["source"] == "CTRPv2"]
    y_data = responses.drop(columns=['source', 'study', 'ic50', 'ec50', 'ec50se', 'einf', 'hs', 'aac1', 'auc1', 'dss1'])
    y_data = y_data.drop_duplicates(subset=['improve_sample_id', 'improve_chem_id'])
    cell_ok = set(y_data['improve_sample_id']) & set(expression.index)
    drug_ok = set(y_data['improve_chem_id']) & set(drugs['improve_chem_id'])

    y_data = y_data[y_data['improve_sample_id'].isin(cell_ok)]
    y_data = y_data[y_data['improve_chem_id'].isin(drug_ok)]
    if len(y_data) > MAX_RESPONSE_ROWS:
        y_data = y_data.sample(n=MAX_RESPONSE_ROWS, random_state=RANDOM_SEED)

    # pyrefly: ignore[not-callable]
    u_cells = sorted(y_data['improve_sample_id'].unique())
    x1 = expression.loc[u_cells]
    x1 = x1.astype(float)
    # pyrefly: ignore[missing-attribute]
    gene_var = x1.var().nlargest(2000).index
    x1 = x1[gene_var]
    print('Scaling')
    x1 = scaler.fit_transform(x1)
    print('Fitting PCA')
    x1 = pca.fit_transform(x1)

    # pyrefly: ignore[not-callable]
    drug_meta_df = drugs.set_index('improve_chem_id')
    # pyrefly: ignore[not-callable]
    u_drugs = sorted(y_data['improve_chem_id'].unique())
    x2 = drug_meta_df.loc[u_drugs]

    cell_index_map = {name:i for i, name in enumerate(u_cells)}
    cell_drug_map = {name:i for i, name in enumerate(u_drugs)}

    # pyrefly: ignore[bad-argument-type]
    y_data['cell_idx'] = y_data['improve_sample_id'].map(cell_index_map)
    # pyrefly: ignore[bad-argument-type]
    y_data['drug_idx'] = y_data['improve_chem_id'].map(cell_drug_map)

    train_df, test_df = train_test_split(y_data, test_size=0.2, random_state=RANDOM_SEED)
    train_auc = scaler.fit_transform(train_df['auc'].values.reshape(-1, 1)).ravel()
    test_auc = scaler.transform(test_df['auc'].values.reshape(-1, 1)).ravel()
    train_df['auc'] = train_auc
    test_df['auc'] = test_auc
    print('Done')
    return train_df, test_df, x1, x2 



def main():
    # Preprocessing the drug response data
    responses = load_responses('data/csa_data/raw_data/y_data/response.tsv')
    expression = load_gene_expression('data/csa_data/raw_data/x_data/cancer_gene_expression.tsv')
    drugs = load_drug_meta('data/csa_data/raw_data/x_data/drug_ecfp4_nbits512.tsv')

    train_df, test_df, x1, x2 = preprocess_data(
        responses=responses,
        drugs=drugs,
        expression=expression
    )


    prngkey = jax.random.key(42)
    k2 = tanimoto_matrix_vmap(jnp.asarray(x2.to_numpy(dtype=float), dtype=jnp.float64))

    guide = AutoNormal(ResGP)
    svi = SVI(
        model=ResGP,
        guide=guide,
        optim=Adam(step_size=0.005),
        loss=TraceEnum_ELBO()
    )

    svi_result = svi.run(
        prngkey,
        3000,
        x1,
        k2,
        train_df['cell_idx'].values,
        train_df['drug_idx'].values,
        train_df['auc'].values
    )   

    params = guide.median(svi_result.params)
    print('Fitted model parameters:')
    # pyrefly: ignore[missing-attribute]
    for name, value in params.items():
        print(f'  {name}: {float(value):.6g}')

    train_cell_idx = jnp.asarray(train_df['cell_idx'].values, dtype=jnp.int32)
    test_cell_idx = jnp.asarray(test_df['cell_idx'].values, dtype=jnp.int32)
    train_drug_idx = jnp.asarray(train_df['drug_idx'].values, dtype=jnp.int32)
    test_drug_idx = jnp.asarray(test_df['drug_idx'].values, dtype=jnp.int32)
    train_y = jnp.asarray(train_df['auc'].values, dtype=jnp.float64)
    test_y = jnp.asarray(test_df['auc'].values, dtype=jnp.float64)

    # pyrefly: ignore[bad-index]
    cell_kernel = rbf_matrix(jnp.asarray(x1, dtype=jnp.float64), params['lengthscale'])
    train_cov = (
        # pyrefly: ignore[bad-index]
        params['sigma'] ** 2
        * cell_kernel[train_cell_idx[:, None], train_cell_idx[None, :]]
        * k2[train_drug_idx[:, None], train_drug_idx[None, :]]
        # pyrefly: ignore[bad-index]
        + (params['sigman'] ** 2 + 1e-6) * jnp.eye(len(train_y))
    )
    test_train_cov = (
        # pyrefly: ignore[bad-index]
        params['sigma'] ** 2
        * cell_kernel[test_cell_idx[:, None], train_cell_idx[None, :]]
        * k2[test_drug_idx[:, None], train_drug_idx[None, :]]
    )
    test_pred = test_train_cov @ jnp.linalg.solve(train_cov, train_y)
    rmse = jnp.sqrt(jnp.mean((test_y - test_pred) ** 2))
    r2 = 1 - jnp.sum((test_y - test_pred) ** 2) / jnp.sum((test_y - jnp.mean(test_y)) ** 2)
    rmse_value = float(rmse)
    r2_value = float(r2)
    print(f'Test RMSE: {rmse_value:.3f}; R²: {r2_value:.3f}')

    elbo = -pd.Series(jax.device_get(svi_result.losses))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(elbo, alpha=0.3, label='ELBO')
    ax.plot(elbo.rolling(100, min_periods=1).mean(), label='100-step mean')
    ax.set(xlabel='SVI step', ylabel='ELBO', title='Training ELBO')
    ax.legend()
    fig.tight_layout()
    fig.savefig('figs/elbo.png', dpi=150)
    plt.close(fig)

    actual = jax.device_get(test_y)
    predicted = jax.device_get(test_pred)
    residuals = actual - predicted
    plot_min = min(actual.min(), predicted.min())
    plot_max = max(actual.max(), predicted.max())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(actual, predicted, alpha=0.7)
    axes[0].plot([plot_min, plot_max], [plot_min, plot_max], linestyle='--')
    axes[0].set(
        xlabel='Observed standardized AUC',
        ylabel='Predicted standardized AUC',
        title=f'Test predictions (R²={r2_value:.3f})'
    )
    axes[1].scatter(predicted, residuals, alpha=0.7)
    axes[1].axhline(0, linestyle='--')
    axes[1].set(xlabel='Predicted standardized AUC', ylabel='Residual')
    axes[2].hist(residuals, bins=30)
    axes[2].set(xlabel='Residual', ylabel='Count', title='Test residuals')
    fig.tight_layout()
    fig.savefig('figs/test_diagnostics.png', dpi=150)
    plt.close(fig)
    print('Saved plots to figs/elbo.png and figs/test_diagnostics.png')

if __name__ == "__main__":
    main()
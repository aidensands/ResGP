from pathlib import Path
from pyexpat import model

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
from gp import ResGP, tanimoto_matrix_vmap

mpl_style(dark=True)
jax.config.update("jax_enable_x64", True)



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
    u_drugs = sorted(drug_meta_df.index.unique())
    x2 = drug_meta_df.loc[u_drugs]

    cell_index_map = {name:i for i, name in enumerate(u_cells)}
    cell_drug_map = {name:i for i, name in enumerate(u_drugs)}

    # pyrefly: ignore[bad-argument-type]
    y_data['cell_idx'] = y_data['improve_sample_id'].map(cell_index_map)
    # pyrefly: ignore[bad-argument-type]
    y_data['drug_idx'] = y_data['improve_chem_id'].map(cell_drug_map)

    train_df, test_df = train_test_split(y_data, test_size=0.2, random_state=42)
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

    svi = SVI(
        model=ResGP,
        guide=AutoNormal(ResGP),
        optim=Adam(lr=0.001),
        loss=TraceEnum_ELBO()
    )

    svi.run(prngkey, 5000)

if __name__ == "__main__":
    main()
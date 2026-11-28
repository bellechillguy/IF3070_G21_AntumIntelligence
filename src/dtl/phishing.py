import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SENTINELS = [
    'durasi_registrasi_domain', 'usia_domain',
    'lalu_lintas_web', 'peringkat_halaman'
]
# Fitur nominal sesuai deskripsi dataset, sedangkan jml dan peringkat tetap numerik
NOMINAL = set('''
alamat_ip token_https domain_punycode port_nonstandar tld_di_path tld_di_subdomain
subdomain_abnormal awalan_akhiran domain_acak layanan_pemendek ekstensi_path
domain_di_merek merek_di_subdomain merek_di_path tld_mencurigakan laporan_statistik
formulir_login favicon_eksternal penggunaan_iframe jendela_popup event_onmouseover
klik_kanan judul_kosong domain_di_judul domain_dengan_copyright domain_terdaftar_whois
catatan_dns indeks_google
'''.split())


def read_data(directory=None):
    if directory is None:
        candidates = [
            ROOT / 'data' / 'classification',
            ROOT / 'data' / 'phishing',
            ROOT / 'data',
            Path.home() / 'Downloads' / 'Klasifikasi Phishing'
        ]
        directory = os.environ.get('PHISHING_DATA_DIR') or next(
            (p for p in candidates if (p / 'sample_submission.csv').is_file()),
            candidates[0]
        )
    files = [
        pd.read_csv(Path(directory) / name, dtype={'id': str})
        for name in ['train.csv', 'test.csv', 'sample_submission.csv']
    ]
    train, test, sample = files
    if train.drop(columns='target').columns.tolist() != test.columns.tolist():
        raise ValueError('inconsistent train and test schema')
    if list(sample) != ['id', 'target'] or set(train.target.unique()) != {0, 1}:
        raise ValueError('expected phishing competition schema')
    for frame in files:
        if frame.id.isna().any() or not frame.id.is_unique:
            raise ValueError('missing or duplicate id')
    if set(sample.id) != set(test.id) or set(train.id) & set(test.id):
        raise ValueError('inconsistent competition IDs')
    return train, test, sample


def prepare(frame, engineered=False):
    x = frame.drop(columns=['id', 'target'], errors='ignore').copy()
    x[SENTINELS] = x[SENTINELS].replace(-1, np.nan)
    if engineered:
        original = x.columns.tolist()
        # Fitur turunan URL dan domain mengacu pada Mohammad et al. (2014)
        missing_count = x.isna().sum(axis=1)
        length = x.panjang_url.where(x.panjang_url > 0)
        x['fraksi_hostname'] = x.panjang_hostname / length
        signs = [
            'jumlah_titik', 'jumlah_tanda_hubung', 'jumlah_at', 'jumlah_tanda_tanya',
            'jumlah_dan', 'jumlah_sama_dengan', 'jumlah_persen', 'jumlah_garis_miring'
        ]
        x['rasio_pemisah_url'] = x[signs].sum(axis=1, skipna=False) / length
        x['tautan_eksternal_estimasi'] = x.jumlah_hyperlink * x.rasio_hyperlink_eksternal
        x['tautan_internal_estimasi'] = x.jumlah_hyperlink * x.rasio_hyperlink_internal
        x['jumlah_fitur_kosong'] = missing_count
        if isinstance(engineered, str):
            if engineered in original or engineered not in x:
                raise ValueError(f'Unknown derived feature: {engineered}')
            x = x[original + [engineered]]
    return x


def feature_types(x):
    return ['categorical' if col in NOMINAL else 'numerical' for col in x]


def profile(frame):
    x = frame.drop(columns=['id', 'target'], errors='ignore')
    result = x.describe().T.rename(columns={'50%': 'median'})
    result['dtype_csv'] = x.dtypes.astype(str)
    result['tree_type'] = feature_types(x)
    result['unique'] = x.nunique()
    result['null_csv'] = x.isna().sum()
    result['sentinel_minus_one'] = 0
    result.loc[SENTINELS, 'sentinel_minus_one'] = x[SENTINELS].eq(-1).sum()
    return result

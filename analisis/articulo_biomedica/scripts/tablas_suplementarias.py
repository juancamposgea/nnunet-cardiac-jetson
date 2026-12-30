"""Tablas S1 (test), S2 (cribado) y S3 (distancias entre bordes) del material suplementario, con
las cabeceras en ingles. Se escriben en ../salida."""
from datos_articulo import *
OUT = os.environ.get('SALIDA', os.path.join(AQUI, '..', 'salida')); os.makedirs(OUT, exist_ok=True)
NOMBRES = {'paciente': 'patient', 'fabricante': 'vendor', 'centro': 'center', 'diagnostico': 'diagnosis', 'n_instantes': 'n_frames',
     'VTD_experto': 'EDV_expert_mL', 'VTD_modelo': 'EDV_model_mL', 'VTS_experto': 'ESV_expert_mL', 'VTS_modelo': 'ESV_model_mL', 'FE_experto': 'EF_expert', 'FE_modelo': 'EF_model', 'error_FE_pp': 'EF_error_pp',
     'TD_experto': 'ED_frame_expert', 'TS_experto': 'ES_frame_expert', 'TD_modelo': 'ED_frame_model', 'TS_modelo': 'ES_frame_model',
     'FE_modelo_en_instantes_experto': 'EF_model_in_expert_frames', 'FE_con_base_experto': 'EF_with_expert_base', 'cortes_basales_dif_TD': 'basal_slices_diff_ED', 'cortes_basales_dif_TS': 'basal_slices_diff_ES',
     'Dice_VI': 'Dice_LV', 'Dice_MIO': 'Dice_MYO', 'Dice_VD': 'Dice_RV', 'Dice_medio': 'Dice_mean',
     'cohorte': 'cohort', 'fase': 'phase', 'estructura': 'structure', 'pixel_mm': 'pixel_mm', 'separacion_cortes_mm': 'slice_spacing_mm', 'Dice': 'Dice', 'Hausdorff_mm': 'Hausdorff_mm', 'Hausdorff_95_mm': 'Hausdorff_95_mm',
     'distancia_media_mm': 'mean_surface_distance_mm', 'Hausdorff_en_corte_mediana_mm': 'within_slice_Hausdorff_median_mm', 'Hausdorff_en_corte_max_mm': 'within_slice_Hausdorff_max_mm', 'n_cortes_comunes': 'n_common_slices'}
VALORES = {'cohorte': {'test': 'test', 'cribado': 'screening'}, 'fase': {'TD': 'ED', 'TS': 'ES'}, 'estructura': {'VI': 'LV', 'MIO': 'MYO', 'VD': 'RV'}}
def guarda(d, n):
    d = d.copy()
    for k, m in VALORES.items():
        if k in d: d[k] = d[k].map(m)
    d.rename(columns=NOMBRES).to_csv(os.path.join(OUT, n), index=False, encoding='utf-8'); print(n, d.shape)
for q, n in (('T', 'Table_S1_test.csv'), ('C', 'Table_S2_screening.csv')):
    d, c, v, di = cohorte(q); F, _ = base_apex(d, c); o = pd.DataFrame(index=d.index); o.index.name = 'paciente'
    o['fabricante'], o['centro'], o['diagnostico'], o['n_instantes'] = d.fab, d.centro, d.pat, d.n.astype(int)
    for k in ('VTD', 'VTS', 'FE'): o[k + '_experto'], o[k + '_modelo'] = d[k + 'e'].round(1), d[k].astype(float).round(1)
    o['error_FE_pp'] = d.e.astype(float).round(1); o['TD_experto'], o['TS_experto'], o['TD_modelo'], o['TS_modelo'] = d.tDe, d.tSe, d.td.astype(int), d.ts.astype(int)
    o['FE_modelo_en_instantes_experto'] = d.FE_ie.astype(float).round(1); o['FE_con_base_experto'] = F.FE_b.astype(float).round(1)
    o['cortes_basales_dif_TD'], o['cortes_basales_dif_TS'] = F.TD_difb.astype(int), F.TS_difb.astype(int)
    for k in ('VI', 'MIO', 'VD'): o['Dice_' + k] = d[k].round(3)
    o['Dice_medio'] = d.dice.round(3); guarda(o.reset_index(), n)
# Tabla S3: distancias en mm, de hausdorff_por_instante.csv (colab/05_hausdorff.py)
h = pd.read_csv(D + 'hausdorff_por_instante.csv').rename(columns={'clase': 'estructura', 'mm_plano': 'pixel_mm', 'mm_corte': 'separacion_cortes_mm', 'dice': 'Dice', 'hd': 'Hausdorff_mm', 'hd95': 'Hausdorff_95_mm', 'assd': 'distancia_media_mm', 'hd2d_mediana': 'Hausdorff_en_corte_mediana_mm', 'hd2d_max': 'Hausdorff_en_corte_max_mm'})
h['Dice'] = h.Dice.round(3); mm = [k for k in h if k.endswith('_mm')]; h[mm] = h[mm].round(2)
guarda(h, 'Table_S3_distances.csv')

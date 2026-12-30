"""Tablas B.1 (Dice), B.2 (fracción de eyección) y B.3 (tiempo) del Apéndice B de la memoria de Electrónica.

Fuentes: registros/ (metricas_calidad_*.csv, fraccion_eyeccion_*.csv y resultados_tiempos_timing_20.json), registros/colab_dic2026/
dice_vs_anotacion.csv (sistema 3, predictor de referencia) y analisis/figuras/datos (xavier_fe_completo.csv y pps.json).
Dice: media de las tres estructuras y de los dos instantes anotados de cada paciente. Tiempo: suma de los instantes de cada estudio.
Uso: python3 tablas_apendice_B.py [carpeta de salida] [carpeta del repositorio]
"""
import json, os, sys
import pandas as pd
AQUI = os.path.dirname(os.path.abspath(__file__)); REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
SAL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AQUI, '..', 'salida'); os.makedirs(SAL, exist_ok=True)
R = REPO + '/registros/'; O, X, D = R + 'orin/', R + 'xavier/oct2026/', R + 'xavier/dic2026/'; A = REPO + '/analisis/figuras/datos/'
MOT = {'FP32_O': O + '%s_fp32.csv', 'FP16_O': O + '%s_fp16.csv', 'FP32_X': X + '%s_fp32.csv', 'FP16_X': X + '%s_fp16.csv', 'EntO': O + '%s_int8.csv',
       'EntX': X + '%s_int8.csv', 'Perc': D + '%s_int8_orig_percentil.csv', 'MinMax': D + '%s_int8_orig_minmax.csv'}
co = pd.read_csv(REPO + '/cohortes/cohorte_test_32.csv').set_index('paciente').sort_index()
# B.1
c = pd.read_csv(R + 'colab_dic2026/dice_vs_anotacion.csv'); c = c[c.sistema.str.startswith('3')]
T = pd.DataFrame({'Fabricante': co.fabricante, 'Ref': c.groupby(c.caso.str[:6]).dice.mean().reindex(co.index)})
for k, f in MOT.items(): d = pd.read_csv(f % 'metricas_calidad'); T[k] = d.set_index('paciente')[['dice_VI', 'dice_MYO', 'dice_VD']].mean(axis=1).groupby(level=0).mean().reindex(co.index)
T.round(4).to_csv(SAL + '/tabla_B1_dice.csv')
# B.2
x = pd.read_csv(A + 'xavier_fe_completo.csv'); fe = lambda f: pd.read_csv(f % 'fraccion_eyeccion').set_index('paciente').reindex(co.index)
F = pd.DataFrame({'Fabricante': co.fabricante, 'Experto': fe(MOT['FP32_O'])['FE_medico_%'], 'Ref': x[x.fuente == 'Colab'].set_index('paciente').FE_pct.reindex(co.index)})
for k, f in MOT.items(): F[k] = fe(f)['FE_IA_%']
F.round(2).to_csv(SAL + '/tabla_B2_fe.csv')
# B.3
pps = json.load(open(A + 'pps.json'))['t20']; ct = pd.read_csv(REPO + '/cohortes/cohorte_tiempo_20.csv').set_index('paciente').sort_index(); Q = pd.DataFrame({'Fabricante': ct.fabricante})
for pl, d in (('O', O), ('X', X)):
    m = pd.DataFrame(json.load(open(d + 'resultados_tiempos_timing_20.json'))['mediciones']); m['pac'] = m.case_id.str[:6]
    if pl == 'O': g = m[m.engine == 'fp16'].groupby('pac').n_slices; Q['Instantes'] = g.size(); Q['Cortes'] = g.first(); Q['Parches'] = (g.sum() * pd.Series(pps)).reindex(ct.index).astype(int)
    for p in ('fp32', 'fp16', 'int8'): Q[f'{p}_{pl}'] = m[m.engine == p].groupby('pac').t_total_s.sum()
Q.round(2).to_csv(SAL + '/tabla_B3_tiempo.csv'); print(T.iloc[:, 1:].mean().round(4).to_dict()); print(Q.iloc[:, 4:].median().round(1).to_dict())

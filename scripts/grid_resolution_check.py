"""So sánh lưới 0,1° và 0,05°: tỉ lệ cháy và PR-AUC của baseline khí hậu (cùng phương pháp ở hai độ phân giải)."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
d = pd.read_parquet('data/v4/interim/firms_points.parquet', columns=['latitude','longitude','satellite','fire_class','vn_date','cell_idx'])
d = d[(d.fire_class == 'forest') & (d.cell_idx >= 0)]
cut = pd.Timestamp('2026-11-02')
d = d[((d.vn_date < cut) & (d.satellite == 'N')) | ((d.vn_date >= cut) & (d.satellite == 'N20'))]  # một cảm biến/ngày như nhãn v4
d = d[(d.vn_date >= '2012-03-01') & (d.vn_date <= '2026-11-20')]
# chỉ số ô con 0,05° trong ô 0,1°: tâm ô 0,1° nằm ở bội số 0,1 -> ô trải [c-0.05, c+0.05)
d['sub'] = ((d.latitude * 20).round(6).astype(float).apply(np.floor).astype(int).astype(str) + '_' +
            (d.longitude * 20).apply(np.floor).astype(int).astype(str))
n10 = 2793
n05_cells = d['sub'].nunique()
n05 = 4 * n10  # cận trên: mỗi ô 0,1° có 4 ô con
for name, lo, hi in [('train', '2012-03-01', '2023-12-31'), ('test', '2025-01-01', '2026-11-20')]:
    s = d[(d.vn_date >= lo) & (d.vn_date <= hi)]
    days = (pd.Timestamp(hi) - pd.Timestamp(lo)).days + 1
    c10 = s[['vn_date','cell_idx']].drop_duplicates().shape[0]
    c05 = s[['vn_date','sub']].drop_duplicates().shape[0]
    print(f'{name}: ô-ngày cháy 0,1° = {c10:,} (tỉ lệ {c10/(n10*days):.4%}) | 0,05° = {c05:,} (tỉ lệ {c05/(n05*days):.4%}) | ô con cháy / ô cha cháy = {c05/c10:.2f}')
# baseline khí hậu: tần suất cháy theo (ô, tháng) trên train, chấm trên test
tr = d[(d.vn_date >= '2012-03-01') & (d.vn_date <= '2023-12-31')]
te = d[(d.vn_date >= '2025-01-01') & (d.vn_date <= '2026-11-20')]
test_days = pd.date_range('2025-01-01', '2026-11-20')
for key, ncell in [('cell_idx', n10), ('sub', None)]:
    cells = np.arange(n10) if key == 'cell_idx' else np.array(sorted(set(d['sub'])))  # 0,05°: ô con từng có cháy + phần còn lại = 0
    trd = tr[['vn_date', key]].drop_duplicates(); trd['m'] = trd.vn_date.dt.month
    ndays_m = pd.Series(pd.date_range('2012-03-01', '2023-12-31').month).value_counts()
    freq = trd.groupby([key, 'm']).size() / trd.groupby([key, 'm']).size().index.get_level_values('m').map(ndays_m).values
    ted = te[['vn_date', key]].drop_duplicates(); ted['y'] = 1
    grid = pd.MultiIndex.from_product([test_days, cells], names=['vn_date', key]).to_frame(index=False)
    grid = grid.merge(ted, how='left', on=['vn_date', key]).fillna({'y': 0})
    grid['m'] = grid.vn_date.dt.month
    grid['p'] = pd.Series(list(zip(grid[key], grid['m']))).map(freq).fillna(0).values
    n_extra = 0 if key == 'cell_idx' else (n05 - len(cells)) * len(test_days)  # ô con chưa từng cháy: p=0, y=0
    y = np.r_[grid.y.values, np.zeros(n_extra)]; p = np.r_[grid.p.values, np.zeros(n_extra)]
    print(f'{"0,1°" if key=="cell_idx" else "0,05°"}: số mẫu {len(y):,}, tỉ lệ cháy {y.mean():.4%}, PR-AUC khí hậu = {average_precision_score(y, p):.4f}, '
          f'top 5% bắt được {y[np.argsort(-p)[:int(0.05*len(p))]].sum()/y.sum():.1%}')

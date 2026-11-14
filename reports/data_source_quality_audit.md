# Data provenance & data-quality audit — PBL6 Wildfire Forecasting

**Ngày audit:** 2026-11-14 (ICT)  
**Phạm vi:** đọc mã nguồn, metadata/contents hiện hữu trong workspace, và tài liệu công khai của nhà cung cấp. Không tải dữ liệu mới, không sửa code, không xóa dữ liệu và không train model.  
**Đối tượng chính:** `data/processed/dataset.parquet`, cùng các nguồn/raw/interim mà pipeline hiện tại tham chiếu.

## Kết luận điều hành

1. Dataset hiện tại là một tập **ô-ngày 0,25° cho dự báo 24 giờ**, không phải hồ sơ “cháy rừng đã xác minh”. Nhãn chính là *active-fire/thermal anomaly* MODIS Terra+Aqua lọc theo rừng Hansen, không phải điều tra hiện trường.
2. GFS trong pipeline là **output dự báo vận hành GFS 00 UTC được truy hồi từ archive**, không phải ERA5/analysis và không phải GFS hindcast/reforecast. Logic chọn run/lead có thể đúng cho backtest nếu archive thực sự giữ nguyên forecast đã phát; nhưng raw `.npz` hiện không lưu URL/`idx`, checksum GRIB, `issued_at`, model version hay thời điểm availability. Vì vậy tính tái lập và chứng minh “đã có tại lúc quyết định” chưa đủ mạnh cho thương mại.
3. Thiếu nhãn Test 2025 là lỗi availability của inventory MODIS trong `items.json`, **không phải lỗi join**: 66.240/167.900 dòng (39,4521%) là NaN theo toàn bộ 460 ô, issue-date 2025-07-03…2025-11-23. Tháng 08–10 là 100% unknown. Test 2025 không được gọi là đánh giá cả năm nếu không báo cáo rõ phần bị loại.
4. Release blocker quan trọng nhất không phải imputation: metadata Parquet không có provenance ngoài metadata pandas; `items.json` không lưu response/query/checksum; `satellite_days()` giả định 8 ngày cho mọi granule MOD14A1/MYD14A1 và coi “có item” là coverage toàn quốc. NASA nêu rõ một granule có thể có ít hơn 8 layer khi không có quan sát, nên giả định này phải được kiểm chứng ở Dataset V2.
5. Phương án ưu tiên: **giữ GFS archived-operational làm weather contract**, thay label training bằng/ghép với **FIRMS science-quality VIIRS S-NPP + NOAA-20 (và NOAA-21 từ 2024)** có manifest granule, còn MODIS chỉ là nguồn so sánh/continuity. ERA5/ERA5-Land chỉ dùng benchmark, climatology và kiểm tra chéo — không dùng làm X của forecast 24h. Chỉ đưa “cháy rừng xác minh” vào benchmark khi có thỏa thuận lấy bản ghi có tọa độ/thời gian từ cơ quan Việt Nam.

Không có nguồn nào ở đây được tuyên bố chính xác tuyệt đối. V2 phải được quyết định sau pilot có đối chiếu định lượng ở cuối báo cáo.

---

## 1. Dấu vết artifact hiện tại và kết quả kiểm tra trực tiếp

| Thuộc tính | Kết quả đo trực tiếp |
|---|---|
| File | `data/processed/dataset.parquet` |
| Kích thước / SHA-256 | 18.600.141 bytes / `fb684ba743de266fc57ecef1148caa2585ebfce86910fb8c544c19250ae5ad24` |
| Parquet | 825.240 rows × 27 columns, 1 row group, `parquet-cpp-arrow 23.0.1`, format 2.6 |
| Không gian / thời gian | 460 ô rừng, 1.794 ngày issue-date, 2021-01-31…2025-12-31 |
| Khoá | không có duplicate `(grid_id, date)`; mọi ngày có đủ đúng 460 dòng |
| Metadata provenance trong file | **Không có** source URL, product/version, checksum input, run/lead, code commit hoặc timestamp build; chỉ có pandas/Arrow schema |
| Nhãn | chỉ nhận `0/1/NaN`; với dòng có nhãn, `label == (n_pixels > 0)` 100%; `label_train == label` 100% |
| Status quan sát | `n_satellites=2` cho toàn bộ 734.160 dòng có nhãn; 73.600 dòng `0`, 17.480 dòng `1` đều là `label=NaN` |
| FRP | `frp_max` có giá trị cho mọi positive và NaN cho mọi negative; đây là metadata nhãn, không được đưa vào X |

### Coverage/missingness thực tế

| Issue year | Rows | `label` known | `label` NaN | NaN % | Ghi chú |
|---|---:|---:|---:|---:|---|
| 2021 | 153.640 | 153.640 | 0 | 0,000% | thiếu 01 ngày GFS nên không có hàng 2021-02-02 |
| 2022 | 167.440 | 152.720 | 14.720 | 8,791% | 32 target-day thiếu một/hai MODIS; thiếu 01 ngày GFS 2022-11-30 |
| 2023 | 167.900 | 160.540 | 7.360 | 4,384% | 16 target-day MODIS unknown |
| 2024 | 168.360 | 165.600 | 2.760 | 1,639% | 6 target-day MODIS unknown cuối năm |
| 2025 | 167.900 | 101.660 | 66.240 | **39,452%** | 144 issue-day unknown toàn quốc |
| Tổng | 825.240 | 734.160 | 91.080 | 11,037% | unknown phải bị loại/masked, không phải 0 |

Các missing feature đáng chú ý:

- `rain_3d` NaN 2.760 rows (6 ngày × 460): 2021-02-03…05 và 2022-12-01…03, là hệ quả rolling window của hai GFS run thiếu.
- `fire_prev_30d` NaN 52.900 rows (115 ngày × 460): 2025-08-03…2025-11-25, sau khi chuỗi MODIS bị gián đoạn. Đây không phải giá trị “không cháy”.
- Tất cả 17 feature gốc khác không NaN trong tập materialized hiện tại; điều đó **không** chứng minh nguồn gốc hoàn chỉnh, vì nhiều giá trị đã là derived/imputed ở bước trước.

## 2. Nguồn gốc chính xác theo biến trong `dataset.parquet`

`date` là issue-date (bản tin dự báo 16:00 ICT), còn nhãn `label[date]` đại diện active fire của ngày UTC `date + 1`. Đây là hợp đồng được mô tả tại `src/data/processing/build_labels.py` và `src/ai/features/build_dataset.py`.

| Cột | Nguồn trực tiếp → biến đổi | Product / URL hoặc ID | Đơn vị, độ phân giải, availability thực tế | Missing / provenance hiện hữu |
|---|---|---|---|---|
| `grid_id`, `lat_center`, `lon_center` | Lưới rừng 460 ô và tâm ô | `data/processed/vietnam_grid_025_forest.geojson`; ranh giới phụ trợ GADM 4.1 (`gadm41_VNM_1`) | ô 0,25° (~27 km); tĩnh | Không có checksum/boundary ID trong Parquet; `vietnam_fraction` cần dùng cùng version boundary |
| `date` | sinh từ ngày có file GFS trong `build_dataset.build()` | GFS run date | issue-date, không phải observation date | Hai ngày GFS thiếu bị **bỏ hàng**: 2021-02-02, 2022-11-30 |
| `rh_min` | min của RH 2 m trên lead 9,18,24,30,33 | NOAA GFS `RH:2 m above ground`, `gfs.YYYYMMDD/00/...pgrb2.0p25.fXXX` | %, GFS global 0,25°; valid interval forecast +9…+33h | raw `.npz` không mang source URL/GRIB checksum/availability time |
| `vpd_mean` | Tetens từ TMP 2 m và RH 2 m tại 5 lead | NOAA GFS `TMP`, `RH` | kPa; derived | source/model version không ghi theo run |
| `tcdc_mean` | mean total cloud cover lead 18,30 | NOAA GFS `TCDC:entire atmosphere` | % (GRIB field; cần lưu unit metadata per message) | có fallback `ave` cho GFS v15; chưa ghi fallback flag per row |
| `dswrf` | downward short-wave radiation lead 30 | NOAA GFS `DSWRF:surface` | W m⁻² (cần xác minh step semantics trong metadata GRIB) | không có field valid-time/step sau materialize |
| `rain_3d`, `t2m_max_7d` | rolling dự báo các issue-day trước; `rain_24h = APCP(0–33)-APCP(0–9)` | NOAA GFS `APCP`, `TMP` | mm / °C | rolling thiếu 2 run gây NaN `rain_3d` ở 6 ngày; code scale estimate với coverage ≥80% |
| `ffmc` | Canadian FWI step từ forecast TMP/RH/wind/rain của GFS | GFS + `src/ai/features/fwi.py` | FFMC không thứ nguyên (0–101 theo hệ FWI) | spin-up và initial state không được ghi thành provenance row-level |
| `days_since_fire`, `fire_prev_30d` | lịch sử `MOD14A1` + `MYD14A1`, forest/confident, chỉ dùng quan sát cũ | MODIS C6.1 `MOD14A1.061`, `MYD14A1.061`, Planetary Computer collection `modis-14A1-061` | fire-day count / days, sensor pixel 1 km nhưng aggregate theo ô 0,25° | unknown satellite coverage gây `fire_prev_30d` NaN; không được median/zero silently |
| `gfa_climatology` | tần suất ignition theo ô-tháng, smoothing strength 500, giới hạn 2003–2020 | Global Fire Atlas; raw `SHP_ignitions.zip`, Zenodo record 17669692; CC-BY 4.0 theo tài liệu repo | spatial product gốc burned-area ~500 m; aggregate 0,25° | raw interim hiện có start 2001-07-07…2026-02-28, nhưng feature cố ý chỉ 2003–2020 — tránh dùng tương lai so với 2021–25 |
| `forest_loss_ratio_2001_2020`, `tree_cover_mean` | aggregate Hansen treecover2000/lossyear; loss cap 2001–2020 | Hansen GFC 2024 v1.12, `https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/...` | % / ratio, data raster 30 m; aggregate toàn ô | version 2024 có thể reprocess historical layers; static snapshot checksum/tile manifest không có trong Parquet |
| `slope_mean` | slope từ DEM trên ô | Copernicus DEM GLO-90, code COG URL `copernicus-dem-90m.s3.amazonaws.com` | degrees; source nominal 90 m, aggregate 0,25° | COG/overview và processing options chưa captured |
| `vietnam_fraction` | phần diện tích ô giao với Việt Nam | GADM 4.1 geometry | ratio [0,1] | grid/boundary checksum chưa linked vào dataset |
| `sin_doy` | `sin(2π·day-of-year/365.25)` | generated | không thứ nguyên | không missing; `cos_doy` được tái tạo trong `src/ai/dataset.py` |
| `label`, `n_pixels`, `frp_max`, `n_satellites` | MODIS active fire của **target day d+1**; inside GADM, Hansen tree cover ≥30%, fire class 8/9; require cả Terra+Aqua | `MOD14A1.061` Terra + `MYD14A1.061` Aqua; FireMask/MaxFRP assets qua Planetary Computer STAC | binary / count / MW / 0–2; native 1 km, aggregate 0,25° | `label=NaN` nếu không đủ hai sensors; `n_satellites` là inventory granule, chưa là per-pixel cloud/observation mask |
| `label_train` | lựa chọn feature-selection hiện tại là nhãn chính | derived from `label` | binary / NaN | đo trực tiếp: bằng `label` mọi dòng valid |
| `label_gfa` | ignition GFA forest mapped target d+1 | Global Fire Atlas | binary auxiliary | không independent ground truth; không mask theo MODIS availability |
| `label_lowconf`, `label_nonforest` | cùng MODIS, respectively class 7 forest / class 8–9 cover<30% | MOD14A1/MYD14A1 + Hansen/GADM | binary auxiliary | NaN khi label chính unknown; không là input model |

### Nguồn trong project nhưng không nằm trong 17 feature cuối

| Nguồn | Dùng ở đâu | Audit note |
|---|---|---|
| MOD13A1/MYD13A1 C6.1 | `modis_ndvi_cells.parquet`, feature candidates | 16 ngày, 500 m/1 km tùy product; source gaps 07–11/2025 và reprocessing. Không được chọn vào final 17. `produced` có lưu ở interim nhưng V2 phải dùng actual publication/availability timestamp, không chỉ giả định `end + 8 days`. |
| NOAA ONI | candidate `oni` | monthly climate index, lag M-1/M-2; không final 17. |
| ESA WorldCover 2021 v200 | `static_cells.parquet`, lớp lọc/raster | 10 m; free CC BY 4.0 with attribution. Không nằm final 17 trực tiếp nhưng ảnh hưởng grid/forest filtering. |
| WorldPop 2020 / OpenStreetMap (Geofabrik) | `human_cells.parquet` | candidates, không final 17. OSM is temporal snapshot and ODbL: cần record extract timestamp/attribution; future roads có thể gây temporal contamination nếu được dùng lại cho historical model. |

## 3. GFS: phân loại, temporal leakage, và khoảng trống bằng chứng

### Kết luận phân loại

`src/data/ingestion/download_gfs.py` gọi trực tiếp:

```text
https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{YYYYMMDD}/00/atmos/
    gfs.t00z.pgrb2.0p25.f{009,018,024,030,033}
```

Nó tải một run 00 UTC và các **forecast lead** tương lai. Vì thế dữ liệu hiện hữu là **archive của operational GFS forecast output**, không phải:

- reanalysis/analysis (ERA5, GDAS analysis),
- GFS/GEFS reforecast-hindcast được tạo lại bằng model cố định,
- observation station series.

NOAA mô tả GFS là forecast component của GDAS và có archive GFS quarter-degree từ 2019; NOMADS cũng công bố GFS 0,25° operational. Xem [NOAA READY archive](https://www.ready.noaa.gov/archives.php) và [NOMADS](https://nomads.ncep.noaa.gov/).

### Có leakage không?

Theo **logic code**, không có direct future-observation weather leakage: issue `t` lấy run 00 UTC ngày `t`, features hợp nhất các lead +9…+33h, đúng chính là horizon dự báo. Nhãn active-fire là day `t+1`, không được đưa vào X.

Tuy nhiên điều này chỉ được coi là *provisionally zero-leakage*, vì còn ba điều kiện chưa được chứng minh bằng artifact:

1. Run 00 UTC phải đã hoàn thành/phân phối trước giờ công bố 16:00 ICT (09 UTC). Không có `availability_at` lưu theo run. Một tài liệu API forecast khác cho thấy global run thường cần 4–6 giờ sau init để phân phối; V2 vẫn phải đo trực tiếp status/time tại NOAA, không dựa vào giả định.
2. S3 object historical có thể bị reprocessed/overwritten theo version GFS. `gfs_cells/*.npz` chỉ có arrays, không có `.idx`, message metadata, ETag/checksum, URL hay source version.
3. `build_dataset` tạo rolling weather/FWI từ forecast của các issue-day trước. Đây hợp lệ nếu mỗi ngày cũng dùng chính forecast available lúc đó; V2 phải preserve run lineage để kiểm tra điều này.

**Đánh giá:** dùng archived operational GFS là lựa chọn đúng nhất trong các nguồn được liệt kê để train/deploy cùng contract forecast. Nhưng provenance hiện tại chưa đủ để chứng minh backtest hay tái lập độc lập.

## 4. MODIS label audit và nguyên nhân Test 2025 thiếu 39,45%

### Logic nhãn hiện tại

`build_labels.py` tạo full panel 460 ô × mọi issue-date 2021–2025, sau đó:

1. target day = issue day + 1 UTC;
2. nhận 1 nếu có pixel `FireMask` class 8/9, inside Vietnam, Hansen tree cover 2000 ≥30%;
3. nhận 0 nếu không có pixel như trên;
4. gán NaN cho `label`, `n_pixels`, `frp_max` nếu target day không có **cả** `MOD` và `MYD` trong `items.json`;
5. chuyển nhãn vào `dataset.parquet` bằng join với feature table.

NASA mô tả MOD14A1/MYD14A1 là Level-3 daily 1 km, được đóng gói 8 ngày; product có fire/no-fire/no-observation và Terra/Aqua cung cấp nhiều lượt quan sát/ngày. Tham khảo [MODIS product page](https://modis.gsfc.nasa.gov/data/dataprod/mod14.php/index.php) và [MODIS fire guide](https://www.earthdata.nasa.gov/sites/default/files/imported/MODIS_Fire_Users_Guide_2.5.pdf).

### Bằng chứng cho gap 2025

| Mốc | Kết quả đọc trực tiếp |
|---|---|
| `data/raw/modis_fire/items.json` | 2.626 item và đúng 2.626 parquet raw tương ứng — không có dấu hiệu item được liệt kê nhưng download file hỏng |
| Last full composite trước gap | `A2025177` (bắt đầu 2025-06-26, cover đến 2025-07-03) cho MOD/MYD |
| Missing source granules | Không có `A2025185`…`A2025313` cho cả hai sensor trong inventory hiện hữu |
| Next MOD | chỉ một item/tile `MOD14A1.A2025321.h28v07...` (không phải full Vietnam tile coverage) |
| Next MYD/full return | `MYD14A1.A2025329` (bắt đầu 2025-11-25) |
| Issue dates with no sensor | 2025-07-03…2025-11-15: 136 days × 460 = 62.560 rows (`n_satellites=0`) |
| Issue dates one sensor | 2025-11-16…2025-11-23: 8 days × 460 = 3.680 rows (`n_satellites=1`) |
| Total Test unknown | 144 days × 460 = **66.240 rows (39,4521%)** |

Do nhãn target day = issue day + 1, source gap 2025-07-04…2025-11-24 hiển thị thành issue-date gap 2025-07-03…2025-11-23. Đây khớp chính xác với cột `n_satellites`; do đó nguyên nhân trực tiếp là **inventory/availability granule upstream**, không phải lỗi merge bảng. Không thể kết luận nguyên nhân sâu hơn (Planetary Computer ingest, query, collection availability hay upstream production) chỉ từ workspace hiện tại; cần đối chiếu CMR/LP DAAC/FIRMS cho cùng granule trước khi đổ lỗi cho NASA product.

### Các rủi ro chất lượng bổ sung

- `satellite_days()` suy coverage chỉ từ tên item và mặc định `offset in range(8)`. NASA cảnh báo một MOD14A1/MYD14A1 product có thể có ít hơn 8 daily layers khi không có dữ liệu. Vì vậy “item tồn tại” không đủ chứng minh mỗi target day observed.
- Coverage được quyết định theo sensor toàn quốc, không theo `tile × day × grid_id`. Item MOD A2025321 chỉ có một tile nhưng hàm vẫn đánh dấu MOD coverage cho toàn bộ Việt Nam. Trong gap này label vẫn NaN vì Aqua thiếu, nhưng logic này sẽ tạo false-negative nếu một sensor chỉ thiếu một phần tile ở lần khác.
- Có 11 `(product, composite start)` có số item khác 6 tile mong đợi (8 composite có 12, hai có 10/11, một có 1). Tên có production timestamp khác nhau cho thấy reprocessing/multiple versions. `modis_fire_pixels.parquet` không có exact duplicate coordinate rows, nhưng provenance hiện tại không chọn deterministic một version per `product/start/tile`; V2 phải làm điều đó và record superseded granule.
- Cả `fire_prev_30d` và engineered fire history phụ thuộc label availability. Một phần code mới biến `NaN` fire history thành 0 để rolling; đó không là future leakage nhưng có nguy cơ coi “không quan sát” là “không cháy” trong feature. V2 cần `history_observed_days` và mask riêng.
- MODIS active-fire không phát hiện chắc mọi cháy (mây, overpass, pixel/subpixel), có thể chứa đốt nương/nguồn nhiệt. Filter WorldCover/Hansen giảm nhưng không loại tuyệt đối sai nhãn.

## 5. So sánh các nguồn thay thế

| Nguồn | Bản chất / coverage 2022–25 | Resolution, latency | Giấy phép/chi phí/vận hành | Giá trị và giới hạn |
|---|---|---|---|---|
| **NASA FIRMS MODIS C6.1** | archive từ Terra 2000, Aqua 2002; NRT/standard | 1 km; NRT global thường trong ~3 giờ; science-quality thay NRT thường 2–5 tháng | NASA Earth science open-data; Earthdata/MAP_KEY, rate limits và attribution phải quản trị | continuity với dataset cũ; không giải quyết triệt để cloud/overpass và đang có gap inventory MODIS hiện hữu |
| **NASA FIRMS VIIRS** (S-NPP, NOAA-20, NOAA-21) | S-NPP từ 2012, NOAA-20 từ 2018, NOAA-21 từ 2024; đủ về lịch cho 2022–25 | 375 m; NRT global thường ~3 giờ, archive science-quality sau latency | cùng quản trị NASA/FIRMS | **ưu tiên V2 label**: finer footprint, đa sensor. Vẫn là thermal anomaly, không field-confirmed; không coi FIRMS và MODIS là independent labels vì cùng họ quan sát/sản phẩm |
| **NOAA GFS historical operational archive** | GFS 0,25° archive từ 2019 theo NOAA READY; code đã có runs 2021–25 (2 lỗi run) | 0,25°, 00/06/12/18 UTC; lead-aware | public endpoint/no per-call fee được quan sát; cần lưu riêng vì retention/version/terms vận hành có thể đổi | **ưu tiên weather production**; chỉ hợp lệ khi persist exact run/init/lead/checksum/availability |
| **NOAA GFS/GEFS reforecast** | hindcast riêng, version/model contract khác operational | depends product | public research archive nhưng selection/license cần đọc từng dataset | hữu ích benchmark forecast skill; **không** thay operational GFS làm X deploy nếu không replay cùng contract |
| **ECMWF ERA5** | reanalysis past; 0,25°, hourly, long coverage | resolution ~31 km, delayed/revised release | CDS account; Copernicus licence/terms, attribution; service/free availability phải verify at rollout | excellent benchmark/climatology/backfill. **Không dùng cho prospective feature** vì assimilates information sau issue time |
| **ERA5-Land** | reanalysis land replay 1950…~5 days trước present | ~9 km/0,1°, hourly | như trên | tốt static/land and weather benchmark; same look-ahead prohibition for production forecast |
| **Open-Meteo Historical Weather** | seamless reanalysis (ERA5/ERA5-Land/IFS analysis) | 0,25/0,1/9 km depending model | commercial licence/API key required for commercial endpoint; source contracts may change | convenient pilot comparison, **không** canonical source and not operation-safe X |
| **Open-Meteo Historical Forecast / Previous Runs** | historical forecast starts around 2021/22; previous runs usually Jan 2024, limited history variable/model | point/bbox API, fixed lead offsets 1–7 days | commercial subscription for commercial use | useful convenience QA. Previous Runs can test lead-specific errors but not necessarily full run/variable history 2022–23 |
| **Open-Meteo Single Runs** | preserves exact run; mostly from 2026-04, IFS HRES 2024-03 | individual init-time run | commercial plan supports it | not enough as sole archive for 2022–25 GFS contract |
| **ESA WorldCover 2021 v200** | global static map for 2021 | 10 m | CC BY 4.0, free with required attribution | recommended static land-cover snapshot; no daily availability issue, but stale after 2021 and cannot infer current forest legality/condition |
| **Vietnam Forest Protection / NFMS / FireWatch / local incidents** | potentially strongest confirmed-event evidence; nationwide open API/export **not verified** | depends record; likely variable/time and access controlled | access agreement and governance required | use as independent validation/curated labels only when timestamp, coordinates, status and provenance are supplied; FireWatch hotspots can overlap MODIS/AVHRR and are not automatically independent |

Internal evidence is not yet a replacement for an authoritative incident feed: `data/events/fire_events_vietnam.json` contains 33 news-derived events and `data/reports/event_validation.parquet` contains 25 matching/validation rows. Their spatial precision varies (for example commune versus district), and the records therefore remain a small, provenance-qualified external validation set—not a source for automatic labels or negatives.

Authoritative references: [FIRMS active-fire coverage/latency](https://firms.modaps.eosdis.nasa.gov/content/active_fire/), [FIRMS archive quality transition](https://firms.modaps.eosdis.nasa.gov/download/), [ERA5-Land description](https://www.ecmwf.int/en/era5-land), [Open-Meteo historical forecast distinctions](https://open-meteo.com/en/docs/historical-forecast-api), [Previous Runs](https://open-meteo.com/en/docs/previous-runs-api), [Single Runs](https://open-meteo.com/en/docs/single-runs-api), [Open-Meteo commercial terms](https://open-meteo.com/en/pricing), [ESA WorldCover data/licence](https://esa-worldcover.org/en/data-access), and [Vietnam NFMS access context](https://sis.kiemlam.gov.vn/vi_VN/g2.1.3.-national-forest-monitoring-system-nfms-).

## 6. Dataset V2 proposal: provenance-first, quality-aware, leakage-safe

### 6.1 Immutable data contracts

Do not overwrite current V1. Build V2 as immutable partitions, for example:

```text
storage/v2/
  source_assets/{provider}/{product}/{version}/{asset_id}.json
  raw/{provider}/{product}/{version}/{YYYY}/{MM}/{asset_id}
  availability/{provider}/{product}/daily_coverage.parquet
  labels/issue_date=YYYY-MM-DD/part-*.parquet
  features/issue_date=YYYY-MM-DD/part-*.parquet
  manifests/{dataset_version}.json
```

Every `source_asset` record must include: provider, product/dataset ID, collection/version, native CRS/resolution, source URL/CMR or STAC ID, license/attribution, query parameters, source temporal start/end, `run_init_utc`/lead/valid-time when forecast, source `available_at_utc` if known, retrieved-at, SHA-256/ETag/size, processing code commit/container version and supersedes relationship.

`dataset.parquet` V2 manifest must list all input asset IDs and hashes plus schema, feature definitions, label policy, split boundaries and build timestamp. A SHA of only the final Parquet is necessary but insufficient.

### 6.2 Row-level quality and missingness model

Keep values and status separate. Suggested fields (names are proposal, not implemented):

| Group | Required flags/fields |
|---|---|
| Forecast weather | `weather_source`, `run_init_utc`, `lead_hours`, `valid_from_utc`, `valid_to_utc`, `available_at_utc`, `weather_complete`, `gfs_product_version`, `weather_asset_sha256`, `weather_missing_reason` |
| Satellite label | `target_start_utc`, `target_end_utc`, `terra_daily_observed`, `aqua_daily_observed`, `viirs_snpp_observed`, `viirs_noaa20_observed`, `tile_coverage_fraction`, `cloud_or_no_observation_flag` where supplied, `label_status={observed,partial,unknown}`, `label_source_version` |
| Fire history | `history_observed_days_7d/30d`, `history_unknown_days_7d/30d`, `history_value_is_imputed`; never infer zero solely from missing source days |
| Static/geography | `static_source_version`, `static_asset_sha256`, `boundary_version`, `forest_mask_definition`, `static_reference_year` |
| Quality decision | `eligible_train`, `eligible_val`, `eligible_test`, `quality_score`, `exclusion_reason[]` |

Rules: unknown label is nullable/unknown, never `0`; partial sensor/tile coverage is not “full negative”; source fail is distinct from cloud/no-observation; imputation produces a mask and never destroys raw missingness.

### 6.3 Cross-validation and temporal-leakage controls

1. Make `issue_at`, `available_at`, `valid_time` first-class timestamps, rather than relying on a `date` convention.
2. Accept a feature only when `source_available_at <= issue_at`; for weather require forecast `run_init <= issue_at` and valid-time within the declared target window. Do not use ERA5 or final observations for those rows.
3. Build satellite-history features only from observations whose acquisition/availability is before issue; propagate coverage masks through rolling windows.
4. Label target is strictly after issue. Apply horizon purge at temporal split boundaries; fit imputer/scaler/priors only on train years.
5. Keep a frozen test window with complete label coverage and report both `all eligible days` and `high-quality/full-coverage` strata. Do not select features/hyperparameters from 2025 test.
6. Compare MODIS vs VIIRS but label their dependence; only a field/agency record with independent collection process can support a “confirmed fire” claim.

## 7. Small pilot before replacement decision

No pilot download was executed in this audit, because the requested scope prohibits data mutation. Run the following approval-gated experiment before altering V1.

### Pilot scope

- **Cells:** 30 cells, stratified North/Central/South, forest fraction and border fraction; include 10 cells with historical positives.
- **Periods:** 2025-03-01…2025-03-14 (known V1 coverage) and 2025-09-01…2025-09-14 (V1 MODIS gap); optionally add 2024-03-01…14 to test repeatability.
- **Assets:** exact GFS 00Z f009…f033 GRIB/index; FIRMS science-quality MODIS + VIIRS S-NPP/NOAA-20 (and NOAA-21 where available); V1 MODIS asset IDs; ERA5/ERA5-Land for *verification only*; one WorldCover COG/tile manifest. Do not pull bulk national archives.

### Required measurements

| Check | Measurement |
|---|---|
| Inventory completeness | expected versus received `sensor × tile × day`; source HTTP/CMR/STAC status and SHA-256 |
| Label coverage | full / partial / unknown cell-days by sensor and period; no unknown converted to 0 |
| V1 gap diagnosis | whether FIRMS/LP-DAAC provides 2025-09 detections while current Planetary Computer inventory is absent; distinguish provider-ingest gap from product gap |
| Label differences | cell-day positive count, Jaccard/precision/recall conditional on a declared reference, detection time difference and distance; also report raw contingency including unknown, not only complete intersection |
| Weather differences | bias/MAE/correlation of V1 GFS aggregate versus direct GFS extraction; ERA5 only as verifying-condition benchmark, never as a replacement forecast feature |
| Operational time | first successful availability of each 00Z GFS run, FIRMS NRT delay, archive stabilization delay, request cost/rate and retry rate |
| Provenance completeness | 100% pilot assets must have URL/ID/version/hash/license/check times; reproduce one cell-day from raw asset to feature/label |

### Decision gates

1. Do not replace a source based only on PR-AUC. First require no untracked asset, deterministic granule/tile de-duplication, and explicit unknown mask.
2. Prefer FIRMS VIIRS label if it materially restores coverage and produces a documented, stable science-quality inventory; retain MODIS as a comparator for continuity rather than silently mixing labels.
3. Retain NOAA GFS if direct re-extraction matches current values within declared numeric tolerance and run availability meets the release schedule. Otherwise change schedule/source contract before retraining.
4. Use ERA5/ERA5-Land only if labelled *retrospective*. It must fail the production eligibility gate for same-day 24h forecast features.
5. Seek data-sharing agreement for Vietnam incident records. Until then, product wording remains “hotspot/fire-risk forecast”, not “confirmed forest-fire forecast”.

## 8. Priority remediation order (proposal only)

1. Freeze V1 file + SHA above, mark 2025-07-03…2025-11-23 label rows as `unknown`, and stratify/qualify every existing Test-2025 metric.
2. Build provenance manifest and availability tables before downloading V2 data.
3. Run the small FIRMS/NOAA pilot; resolve MODIS STAC granule gap and deterministic reprocessing selection.
4. Materialize V2 only after pilot review; maintain V1 as a reproducible baseline.
5. Establish controlled access to confirmed Vietnam incidents and a human validation workflow; use it as independent evaluation, not automatic negative labeling.

## Evidence and limitations

- Local evidence: `dataset.parquet`, `labels.parquet`, `features_candidates.parquet`, `modis_fire_pixels.parquet`, `items.json`, `gfs_cells/manifest.json`, source modules and project documentation were read directly.
- Existing GFS manifest has 1.813 completed and 2 recorded errors, while 1.824 `.npz` files exist; this mismatch itself is a provenance warning. The final feature table reflects exactly two absent issue dates, but no manifest can prove the extra files’ lineage.
- The local audit proves the *current inventory pattern*, not the reason NASA/Planetary Computer omitted the 2025 granules. That requires the pilot against original NASA archive endpoints.
- Licence statements above summarize provider documentation, not legal advice. Before commercial launch, retain the licence snapshot, attribution text, API agreement/rate policy and any Vietnam data-sharing agreement with the release manifest.

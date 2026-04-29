"""
watershed_analysis.py
---------------------
参考: https://sk-lb.net/qgis-hydro001/

GRASSのコマンドラインツールを使って参考サイトと同じ手順で流域解析を実施する。

  手順:
    1. DEMをUTM投影座標系に変換（地理座標系では動作しないため）
    2. r.fill.dir  : 窪地を埋める
    3. r.watershed : 流域ラベル・流積・流向・河川セグメントを一括生成
    4. r.stream.extract : 流路をベクタ化
    5. polygonize  : 流域界ラスタをポリゴンベクタ化

CSVによる範囲指定（オプション）:
  input/extent.csv を用意するとその範囲にクリップしてから解析する。

  形式①: 矩形範囲（1行）
    lon_min,lat_min,lon_max,lat_max
    138.0,35.5,139.0,36.0

  形式②: ポイントリスト（複数行）
    lon,lat
    138.2,35.7
    138.5,35.9

出力ファイル:
  output/<stem>_rivers.geojson    : 落水線（ラインベクタ）
  output/<stem>_watershed.geojson : 流域界（ポリゴンベクタ、basin_id・area_km2 付き）

必要なソフトウェア:
  - GRASS GIS 8.x （QGISと同時にインストールされる）
  - Python: rasterio, geopandas, pandas, numpy

GRASS_BIN の設定:
  スクリプト冒頭の GRASS_BIN をご自身の環境に合わせて変更してください。
  例) Windows (QGIS同梱): C:/Program Files/QGIS 3.40/apps/grass/grass84/bin/grass.bat
"""

import os
import sys
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.mask import mask as rasterio_mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.features import shapes as rasterio_shapes
import geopandas as gpd
from shapely.geometry import box, shape

warnings.filterwarnings("ignore")

# ============================================================
# ★ 環境設定 ― 通常はそのまま使えます（自動探索） ★
# ============================================================

# GRASS_BIN を明示指定したい場合はここに書く（空文字のままなら自動探索）
GRASS_BIN_OVERRIDE = ""

def _find_grass_bin() -> str:
    """GRASS実行ファイルを自動探索する。見つからなければ空文字を返す。"""
    import shutil, os
    from pathlib import Path

    # 1. 明示指定があれば最優先
    if GRASS_BIN_OVERRIDE:
        return GRASS_BIN_OVERRIDE

    # 2. PATH上に grass / grass84 / grass8 があれば使う
    for name in ("grass", "grass84", "grass8", "grass.bat", "grass84.bat"):
        found = shutil.which(name)
        if found:
            return found

    # 3. Windows: QGIS スタンドアロンインストーラーの典型的なパスを探索
    candidates = []
    for prog in [
        r"C:\Program Files",
        r"C:\Program Files (x86)",
        os.environ.get("PROGRAMFILES", ""),
        os.environ.get("PROGRAMFILES(X86)", ""),
    ]:
        if not prog:
            continue
        prog_path = Path(prog)
        for qgis_dir in sorted(prog_path.glob("QGIS*"), reverse=True):
            # 優先①: QGIS 4.x / 3.x スタンドアロン → bin/grass*.bat, bin/grass*.exe
            for grass_exe in sorted(
                list(qgis_dir.glob("bin/grass*.bat")) +
                list(qgis_dir.glob("bin/grass*.exe")),
                reverse=True,
            ):
                candidates.append(str(grass_exe))
            # 優先②: apps/grass 以下に同梱されている場合
            for grass_exe in sorted(
                list(qgis_dir.glob("apps/grass/grass*/bin/grass*.bat")) +
                list(qgis_dir.glob("apps/grass/grass*/bin/grass*.exe")) +
                list(qgis_dir.glob("apps/grass/grass-*/bin/grass*.bat")) +
                list(qgis_dir.glob("apps/grass/grass-*/bin/grass*.exe")),
                reverse=True,
            ):
                candidates.append(str(grass_exe))

    # 4. OSGeo4W 標準インストール先
    for osgeo in [r"C:\OSGeo4W", r"C:\OSGeo4W64"]:
        p = Path(osgeo)
        for grass_exe in sorted(
            list(p.glob("bin/grass*.bat")) + list(p.glob("bin/grass*.exe")),
            reverse=True,
        ):
            candidates.append(str(grass_exe))

    for c in candidates:
        if Path(c).exists():
            return c

    return ""

# 起動時に一度だけ探索
GRASS_BIN = _find_grass_bin()
if GRASS_BIN:
    print(f"[GRASS] 実行ファイルを検出: {GRASS_BIN}")
else:
    print("[GRASS] 実行ファイルが見つかりません → pyshedsでフォールバック実行します")
    print("        手動指定する場合: GRASS_BIN_OVERRIDE にパスを設定してください")

# ============================================================
# パラメータ設定
# ============================================================
INPUT_DIR  = Path("input")
OUTPUT_DIR = Path("output")
EXTENT_CSV = INPUT_DIR / "extent.csv"

# 流域分割・流路抽出の閾値（セル数）
# 小さくすると細かい支流・小流域まで抽出、大きくすると主要河川・大流域のみ
FLOW_THRESHOLD = 2000


# ============================================================
# CSV読み込み
# ============================================================
def load_extent_from_csv(csv_path: Path):
    if not csv_path.exists():
        return None

    print(f"[範囲指定] CSVを読み込み中: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    if {"lon_min", "lat_min", "lon_max", "lat_max"}.issubset(df.columns):
        r = df.iloc[0]
        lon_min, lat_min = float(r["lon_min"]), float(r["lat_min"])
        lon_max, lat_max = float(r["lon_max"]), float(r["lat_max"])
        print(f"      矩形範囲 lon:[{lon_min},{lon_max}]  lat:[{lat_min},{lat_max}]")
    elif {"lon", "lat"}.issubset(df.columns):
        lon_min, lon_max = float(df["lon"].min()), float(df["lon"].max())
        lat_min, lat_max = float(df["lat"].min()), float(df["lat"].max())
        print(f"      {len(df)}点のBBox lon:[{lon_min},{lon_max}]  lat:[{lat_min},{lat_max}]")
    else:
        raise ValueError(
            f"extent.csv のヘッダーが不正です。実際: {list(df.columns)}\n"
            "  形式①: lon_min,lat_min,lon_max,lat_max\n"
            "  形式②: lon,lat"
        )

    if lon_min >= lon_max or lat_min >= lat_max:
        raise ValueError(f"範囲が不正 (min>=max): lon=[{lon_min},{lon_max}] lat=[{lat_min},{lat_max}]")

    return (lon_min, lat_min, lon_max, lat_max)


# ============================================================
# DEMクリップ（地理座標系のまま）
# ============================================================
def clip_dem(dem_path: Path, extent, out_path: Path) -> Path:
    if extent is None:
        return dem_path

    lon_min, lat_min, lon_max, lat_max = extent
    clip_geom = box(lon_min, lat_min, lon_max, lat_max)

    with rasterio.open(dem_path) as src:
        if not src.crs.is_geographic:
            clip_gdf = gpd.GeoDataFrame(geometry=[clip_geom], crs="EPSG:4326").to_crs(src.crs)
            geoms = [clip_gdf.geometry.iloc[0].__geo_interface__]
        else:
            geoms = [clip_geom.__geo_interface__]

        out_img, out_tf = rasterio_mask(src, geoms, crop=True, nodata=src.nodata)
        meta = src.meta.copy()
        meta.update(height=out_img.shape[1], width=out_img.shape[2], transform=out_tf)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(out_img)

    print(f"      クリップ済みDEM: {out_img.shape[1]}行 × {out_img.shape[2]}列")
    return out_path


# ============================================================
# 投影座標系（UTM）へ変換
# ============================================================
def reproject_to_utm(dem_path: Path, out_path: Path) -> Path:
    with rasterio.open(dem_path) as src:
        if not src.crs.is_geographic:
            print(f"      既に投影座標系 (EPSG:{src.crs.to_epsg()}) のためスキップ")
            return dem_path

        bounds = src.bounds
        center_lon = (bounds.left + bounds.right) / 2
        center_lat = (bounds.bottom + bounds.top) / 2
        utm_zone   = int((center_lon + 180) / 6) + 1
        utm_epsg   = 32600 + utm_zone if center_lat >= 0 else 32700 + utm_zone
        utm_crs    = CRS.from_epsg(utm_epsg)
        print(f"      投影変換: EPSG:{src.crs.to_epsg()} → EPSG:{utm_epsg}")

        transform, width, height = calculate_default_transform(
            src.crs, utm_crs, src.width, src.height, *src.bounds
        )
        meta = src.meta.copy()
        meta.update(crs=utm_crs, transform=transform, width=width, height=height)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **meta) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=utm_crs,
                    resampling=Resampling.bilinear,
                )
    return out_path


# ============================================================
# GRASSコマンド実行ヘルパー
# ============================================================
def run_grass_cmd(args: list, gisdb: Path, location: str, mapset: str = "PERMANENT", ignore_errors=False):
    """
    GRASS GIS の個別コマンドを --exec で実行する（sh不要・Windows対応）。
    args: ["r.watershed", "elevation=dem", ...] のようなリスト
    """
    mapset_path = str(gisdb / location / mapset)
    cmd = [GRASS_BIN, "--text", mapset_path, "--exec"] + args

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    # ERROR6 は無視してよい（参考サイト記載）
    stderr_filtered = "\n".join(
        l for l in result.stderr.splitlines()
        if "ERROR 6" not in l
        and "Concurrent mapset locking" not in l
        and l.strip()
    )
    if stderr_filtered:
        print(f"      [GRASS {args[0]}] {stderr_filtered}")
    if not ignore_errors and result.returncode != 0:
        raise RuntimeError(
            f"GRASSコマンドが失敗しました: {args[0]} (code={result.returncode})\n{result.stderr}"
        )
    return result.stdout


def grass_available() -> bool:
    if not GRASS_BIN:
        return False
    p = Path(GRASS_BIN)
    return p.exists() or shutil.which(GRASS_BIN) is not None


# ============================================================
# メイン解析（GRASS版）
# ============================================================
def analyze_dem_grass(dem_path: Path, utm_path: Path, stem: str) -> None:
    """
    GRASSを使って参考サイトと同じ手順で解析する:
      r.fill.dir → r.watershed → r.stream.extract → polygonize
    """
    with tempfile.TemporaryDirectory(prefix="grass_") as tmpdir:
        gisdb    = Path(tmpdir)
        location = "watershed_loc"
        mapset   = "PERMANENT"

        # ── GRASS ロケーション作成 ──
        print("      GRASSロケーションを作成中...")
        with rasterio.open(utm_path) as src:
            epsg = src.crs.to_epsg()

        subprocess.run(
            [GRASS_BIN, "--text", "-c", f"EPSG:{epsg}",
             str(gisdb / location), "--exec", "exit"],
            capture_output=True, check=True,
        )

        dem_tif  = str(utm_path.resolve())
        out_base = str((OUTPUT_DIR / stem).resolve())
        mapset_path = str(gisdb / location / mapset)

        def gc(args, ignore_errors=False):
            """ショートハンド: GRASSコマンドを1つ実行"""
            run_grass_cmd(args, gisdb, location, mapset, ignore_errors=ignore_errors)

        print("      GRASS解析を実行中...")

        # DEMをインポート
        print("      [1/5] r.in.gdal ...")
        gc(["r.in.gdal", f"input={dem_tif}", "output=dem", "--overwrite"])

        # 計算領域設定
        gc(["g.region", "raster=dem"])

        # 1. 窪地を埋める
        print("      [2/5] r.fill.dir ...")
        gc(["r.fill.dir", "input=dem", "output=dem_filled",
            "outdir=dem_dir", "areas=dem_areas", "format=grass", "--overwrite"],
           ignore_errors=True)  # ERROR6等を無視

        # 2. 流域界・流積・流向・河川セグメントを一括生成
        print(f"      [3/5] r.watershed (threshold={FLOW_THRESHOLD}) ...")
        gc(["r.watershed",
            "elevation=dem_filled",
            f"threshold={FLOW_THRESHOLD}",
            "accumulation=accumulation",
            "drainage=drainage",
            "basin=basin",
            "stream=stream",
            "--overwrite"])

        # 3. 流路をベクタ化
        print("      [4/5] r.stream.extract ...")
        gc(["r.stream.extract",
            "elevation=dem_filled",
            "accumulation=accumulation",
            f"threshold={FLOW_THRESHOLD}",
            "stream_vector=rivers_vec",
            "--overwrite"])

        # 4. ラスタをGeoTIFFエクスポート
        print("      [5/5] r.out.gdal + v.out.ogr ...")
        gc(["r.out.gdal", "input=basin",
            f"output={out_base}_basin.tif", "format=GTiff", "--overwrite"])
        gc(["r.out.gdal", "input=stream",
            f"output={out_base}_stream.tif", "format=GTiff", "--overwrite"],
           ignore_errors=True)

        # 5. 流路ベクタをGeoJSONエクスポート
        gc(["v.out.ogr", "input=rivers_vec",
            f"output={out_base}_rivers.geojson",
            "format=GeoJSON", "type=line", "--overwrite"])

    # ── 6. 流域界ラスタをポリゴンベクタ化（polygonize）──
    basin_tif = OUTPUT_DIR / f"{stem}_basin.tif"
    if not basin_tif.exists():
        print("      警告: 流域界ラスタが生成されませんでした。")
        return

    print("      流域界ラスタをポリゴン変換中...")
    polygons = []
    with rasterio.open(basin_tif) as src:
        basin_arr  = src.read(1).astype(np.int32)
        basin_crs  = src.crs
        basin_tf   = src.transform
        nodata_val = src.nodata if src.nodata is not None else 0

    for geom, val in rasterio_shapes(basin_arr, transform=basin_tf):
        if int(val) > 0 and int(val) != int(nodata_val):
            polygons.append({"geometry": shape(geom), "basin_id": int(val)})

    if not polygons:
        print("      警告: 流域ポリゴンが生成されませんでした。")
    else:
        ws_gdf = gpd.GeoDataFrame(polygons, crs=basin_crs)
        ws_gdf = ws_gdf.dissolve(by="basin_id").reset_index()
        ws_gdf["area_km2"] = ws_gdf.geometry.area / 1e6
        ws_gdf = ws_gdf[ws_gdf["area_km2"] > 0].reset_index(drop=True)

        # GeoJSONはEPSG:4326で出力
        ws_gdf = ws_gdf.to_crs("EPSG:4326")
        out_ws = OUTPUT_DIR / f"{stem}_watershed.geojson"
        ws_gdf.to_file(str(out_ws), driver="GeoJSON")
        print(f"      流域数: {len(ws_gdf)}")
        print(f"      出力: {out_ws}")

    # 中間ラスタを削除
    for tmp in [basin_tif, OUTPUT_DIR / f"{stem}_stream.tif"]:
        if tmp.exists():
            tmp.unlink()

    # 流路GeoJSONをEPSG:4326に変換（GRASSのエクスポートはUTMのため）
    out_rivers = OUTPUT_DIR / f"{stem}_rivers.geojson"
    if out_rivers.exists():
        rv = gpd.read_file(str(out_rivers))
        if rv.crs and not rv.crs.equals(CRS.from_epsg(4326)):
            rv = rv.to_crs("EPSG:4326")
            rv.to_file(str(out_rivers), driver="GeoJSON")
        print(f"      出力: {out_rivers}")


# ============================================================
# メイン解析（pysheds版フォールバック）
# ============================================================
def analyze_dem_pysheds(dem_path: Path, utm_path: Path, stem: str) -> None:
    """GRASSが使えない場合のフォールバック（pysheds使用）"""
    if not hasattr(np, "in1d"):
        np.in1d = np.isin

    from pysheds.grid import Grid
    from skimage.segmentation import watershed as skimage_watershed
    from skimage.feature import peak_local_max

    grid = Grid.from_raster(str(utm_path))
    dem  = grid.read_raster(str(utm_path))

    print("      ピットフィル・平坦部解消...")
    inflated = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))

    DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)
    print("      流向・流積計算...")
    fdir = grid.flowdir(inflated, dirmap=DIRMAP)
    acc  = grid.accumulation(fdir, dirmap=DIRMAP)
    print(f"      最大流積値: {int(np.max(acc)):,} セル")

    # 落水線
    branches = grid.extract_river_network(fdir, acc > FLOW_THRESHOLD, dirmap=DIRMAP)
    features = branches.get("features", [])
    if features:
        rivers_gdf = gpd.GeoDataFrame(
            [{"geometry": shape(f["geometry"])} for f in features], crs=grid.crs
        ).to_crs("EPSG:4326")
        out_rivers = OUTPUT_DIR / f"{stem}_rivers.geojson"
        rivers_gdf.to_file(str(out_rivers), driver="GeoJSON")
        print(f"      落水線セグメント数: {len(features)}  出力: {out_rivers}")

    # 流域界（watershed segmentation）
    acc_arr   = np.array(acc)
    nodata_v  = acc.nodata if hasattr(acc, "nodata") else -1
    valid     = (acc_arr != nodata_v) & (acc_arr >= 0)
    acc_clean = np.where(valid, acc_arr, 0).astype(np.float32)

    min_dist = max(5, int(FLOW_THRESHOLD ** 0.5))
    peaks    = peak_local_max(acc_clean, min_distance=min_dist,
                               threshold_abs=FLOW_THRESHOLD, exclude_border=True)
    print(f"      流域出口候補数: {len(peaks)}")

    if len(peaks) > 0:
        markers = np.zeros_like(acc_clean, dtype=np.int32)
        for idx, (r, c) in enumerate(peaks, 1):
            markers[r, c] = idx
        labels = skimage_watershed(-acc_clean, markers=markers, mask=valid)

        polygons = []
        for geom, val in rasterio_shapes(labels.astype(np.uint32), transform=grid.affine):
            if int(val) > 0:
                polygons.append({"geometry": shape(geom), "basin_id": int(val)})

        if polygons:
            ws_gdf = gpd.GeoDataFrame(polygons, crs=grid.crs)
            ws_gdf = ws_gdf.dissolve(by="basin_id").reset_index()
            ws_gdf["area_km2"] = ws_gdf.geometry.area / 1e6
            ws_gdf = ws_gdf[ws_gdf["area_km2"] > 0].to_crs("EPSG:4326")
            out_ws = OUTPUT_DIR / f"{stem}_watershed.geojson"
            ws_gdf.to_file(str(out_ws), driver="GeoJSON")
            print(f"      流域数: {len(ws_gdf)}  出力: {out_ws}")


# ============================================================
# 1ファイルの処理フロー
# ============================================================
def analyze_dem(dem_path: Path, extent) -> None:
    stem = dem_path.stem
    print(f"\n{'='*60}")
    print(f"処理開始: {dem_path.name}")
    print(f"{'='*60}")

    tmp_files = []

    # 0a. クリップ
    if extent is not None:
        print("[前処理] 指定範囲へのクリップ...")
        clipped = OUTPUT_DIR / f"_tmp_{stem}_clipped.tif"
        work    = clip_dem(dem_path, extent, clipped)
        tmp_files.append(clipped)
    else:
        work = dem_path

    # 0b. UTM投影変換
    print("[前処理] 投影座標系（UTM）へ変換...")
    utm_path = OUTPUT_DIR / f"_tmp_{stem}_utm.tif"
    work = reproject_to_utm(work, utm_path)
    if utm_path.exists():
        tmp_files.append(utm_path)

    # 解析本体
    if grass_available():
        print(f"[解析] GRASSを使用: {GRASS_BIN}")
        analyze_dem_grass(dem_path, work, stem)
    else:
        print("[解析] GRASSが見つかりません。pyshedsでフォールバック実行します。")
        print(f"       GRASS_BIN = {GRASS_BIN}")
        print("       GRASSを使用する場合はスクリプト冒頭の GRASS_BIN を設定してください。")
        analyze_dem_pysheds(dem_path, work, stem)

    # 一時ファイル削除
    for t in tmp_files:
        if t.exists():
            t.unlink()

    print(f"完了: {stem}")


# ============================================================
# エントリポイント
# ============================================================
def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    extent    = load_extent_from_csv(EXTENT_CSV)
    dem_files = sorted(
        list(INPUT_DIR.glob("*.tif")) + list(INPUT_DIR.glob("*.tiff"))
    )

    if not dem_files:
        print(f"エラー: '{INPUT_DIR}' にDEMファイル（.tif/.tiff）が見つかりません。")
        sys.exit(1)

    print(f"DEMファイル数: {len(dem_files)}")
    for p in dem_files:
        print(f"  - {p.name}")

    for dem_path in dem_files:
        try:
            analyze_dem(dem_path, extent)
        except Exception as e:
            print(f"\n[エラー] {dem_path.name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*60}")
    print("全処理完了")
    print(f"出力フォルダ: {OUTPUT_DIR.resolve()}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

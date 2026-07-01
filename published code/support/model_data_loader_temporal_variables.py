from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence
import numpy as np
import pandas as pd
import ml_backend as ml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORMS_PATH = PROJECT_ROOT / "data_cache" / "relevant_storm_tracks.feather"
DEFAULT_WEATHER_DB = Path("/Users/aaronspaulding/data/weather_db_hurricane_regions")


@dataclass(frozen=True)
class TemporalCellOrder:
    h3_index: np.ndarray

    @property
    def num_cells(self) -> int:
        return int(self.h3_index.shape[0])


@dataclass(frozen=True)
class StormMeta:
    storm_id: str
    storm_name: str
    stems: tuple[str, ...]


@dataclass(frozen=True)
class StormBatch:
    storm_id: str
    storm_name: str
    gust_speed: object  # ml array/tensor
    accumulated_precipitation: object  # ml array/tensor
    outages: object  # ml array/tensor
    storm_track_mask: object  # ml array/tensor


@dataclass(frozen=True)
class AggregatedStorm:
    storm_id: str
    storm_name: str
    weather: np.ndarray
    outage_sum: np.ndarray
    outage_mask_any: np.ndarray


def _to_utc_naive(ts: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        return ts
    return ts.tz_convert("UTC").tz_localize(None)


def _storm_hours(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    start_ = _to_utc_naive(start).floor("h")
    end_ = _to_utc_naive(end).ceil("h") + pd.to_timedelta(1, "d")
    return pd.date_range(start_, end_, freq="h")


def _file_stem(dt: pd.Timestamp) -> str:
    return dt.strftime("%Y_%m_%dT%H_%M_%S")


def _load_hour_arrays(paths: tuple[str, str, str, str]):
    gust_path, precip_path, outage_path, mask_path = paths
    return (
        ml.from_numpy(np.load(gust_path)),
        ml.from_numpy(np.load(precip_path)),
        ml.from_numpy(np.load(outage_path)),
        ml.from_numpy(np.load(mask_path)),
    )


def _as_numpy(x, dtype=None) -> np.ndarray:
    arr = np.array(x, copy=False)
    return arr.astype(dtype, copy=False) if dtype is not None else arr


def build_reorder_idx(
    static_h3_index: np.ndarray, temporal_h3_index: np.ndarray
) -> np.ndarray:
    temporal_lookup = {str(idx): i for (i, idx) in enumerate(temporal_h3_index)}
    reorder_idx = np.array(
        [temporal_lookup.get(str(idx), -1) for idx in np.asarray(static_h3_index)],
        dtype=np.int32,
    )
    missing = int(np.sum(reorder_idx < 0))
    if missing:
        raise ValueError(f"Missing {missing} static cells in temporal order mapping.")
    return reorder_idx


def load_temporal_cell_order(
    weather_db_directory: Path | str = DEFAULT_WEATHER_DB,
) -> TemporalCellOrder:
    weather_db_directory = Path(weather_db_directory)
    h3_index = pd.read_feather(
        weather_db_directory / "h3_cells_cached.feather", columns=["index"]
    )["index"].to_numpy()
    return TemporalCellOrder(h3_index=h3_index)


class TemporalStormLoader:

    def __init__(
        self,
        cell_order: TemporalCellOrder,
        storms_path: Path | str = DEFAULT_STORMS_PATH,
        weather_db_directory: Path | str = DEFAULT_WEATHER_DB,
        storm_names: Optional[Sequence[str]] = None,
        max_workers: Optional[int] = None,
        output_dtype=ml.float32,
    ):
        self.cell_order = cell_order
        self.storms_path = Path(storms_path)
        self.weather_db_directory = Path(weather_db_directory)
        self.gust_dir = self.weather_db_directory / "gust_speed"
        self.precip_dir = self.weather_db_directory / "accumulated_precipitation"
        self.outage_dir = self.weather_db_directory / "outage"
        self.mask_dir = self.weather_db_directory / "storm_track_mask"
        self.max_workers = max_workers
        self.output_dtype = output_dtype
        selected_names = {name.upper() for name in storm_names} if storm_names else None
        storms_df = pd.read_feather(self.storms_path)[::-1].reset_index(drop=True)
        if selected_names:
            storms_df = storms_df[
                storms_df["NAME"].str.upper().isin(selected_names)
            ].reset_index(drop=True)
        storms: list[StormMeta] = []
        for _, row in storms_df.iterrows():
            datetimes = _storm_hours(row["datetime_min"], row["datetime_max"])
            storms.append(
                StormMeta(
                    storm_id=str(row["SID"]),
                    storm_name=str(row["NAME"]),
                    stems=tuple((_file_stem(dt) for dt in datetimes)),
                )
            )
        if not storms:
            raise ValueError("No storms matched selection.")
        self.storms = storms
        self._storm_by_id = {storm.storm_id: storm for storm in storms}

    def _paths_for_stems(self, stems: Sequence[str]) -> list[tuple[str, str, str, str]]:
        return [
            (
                str(self.gust_dir / f"{stem}.npy"),
                str(self.precip_dir / f"{stem}.npy"),
                str(self.outage_dir / f"{stem}.npy"),
                str(self.mask_dir / f"{stem}.npy"),
            )
            for stem in stems
        ]

    def load_storm(self, storm_id: str) -> StormBatch:
        storm = self._storm_by_id.get(storm_id)
        if storm is None:
            raise ValueError(f"Unknown storm_id: {storm_id}")
        paths = self._paths_for_stems(storm.stems)
        workers = (
            len(paths) if self.max_workers is None else max(1, int(self.max_workers))
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            loaded = list(pool.map(_load_hour_arrays, paths))
        gust = ml.stack([row[0] for row in loaded], axis=1)
        precip = ml.stack([row[1] for row in loaded], axis=1)
        outage = ml.stack([row[2] for row in loaded], axis=1)
        mask = ml.stack([row[3] for row in loaded], axis=1)
        if self.output_dtype is not None:
            if ml.BACKEND == "pytorch":
                gust = gust.to(self.output_dtype)
                precip = precip.to(self.output_dtype)
                outage = outage.to(self.output_dtype)
            else:  # mlx
                gust = gust.astype(self.output_dtype)
                precip = precip.astype(self.output_dtype)
                outage = outage.astype(self.output_dtype)
        if gust.shape[0] != self.cell_order.num_cells:
            raise ValueError(
                f"Cell count mismatch: data has {gust.shape[0]}, expected {self.cell_order.num_cells}."
            )
        return StormBatch(
            storm_id=storm.storm_id,
            storm_name=storm.storm_name,
            gust_speed=gust,
            accumulated_precipitation=precip,
            outages=outage,
            storm_track_mask=mask,
        )


def build_temporal_loader(
    cell_order: TemporalCellOrder,
    storm_name: str | None = "ISAIAS",
    storm_names: Optional[Sequence[str]] = None,
    storms_path: Path | str = DEFAULT_STORMS_PATH,
    weather_db_directory: Path | str = DEFAULT_WEATHER_DB,
    max_workers: Optional[int] = None,
    output_dtype=ml.float32,
) -> TemporalStormLoader:
    selected = (
        storm_names
        if storm_names is not None
        else (storm_name,) if storm_name else None
    )
    return TemporalStormLoader(
        cell_order=cell_order,
        storms_path=storms_path,
        weather_db_directory=weather_db_directory,
        storm_names=selected,
        max_workers=max_workers,
        output_dtype=output_dtype,
    )


def aggregate_storm_batch(
    storm_batch: StormBatch, reorder_idx: np.ndarray
) -> AggregatedStorm:
    # Reorder the storm data
    gust = ml.index_select(storm_batch.gust_speed, 0, reorder_idx)
    precip = ml.index_select(storm_batch.accumulated_precipitation, 0, reorder_idx)
    outage = ml.index_select(storm_batch.outages, 0, reorder_idx)
    track_mask = ml.index_select(storm_batch.storm_track_mask, 0, reorder_idx)

    # Convert to float32 and int8
    gust = ml.to_dtype(gust, ml.float32)
    precip = ml.to_dtype(precip, ml.float32)
    outage = ml.to_dtype(outage, ml.float32)
    track_mask = ml.to_dtype(track_mask, ml.int8)

    valid_hour = track_mask == 0
    outage_valid = valid_hour & (outage >= 0.0)
    zero = ml.tensor(0.0, dtype=ml.float32)
    neg = ml.tensor(-1000000000.0, dtype=ml.float32)
    valid_f = ml.to_dtype(valid_hour, ml.float32)

    outage_sum = ml.sum(ml.where(outage_valid, outage, zero), axis=1)
    outage_mask_any = ml.sum(ml.to_dtype(outage_valid, ml.float32), axis=1) > 0.0

    max_gust = ml.max(ml.where(valid_hour, gust, neg), axis=1)
    max_precip = ml.max(ml.where(valid_hour, precip, neg), axis=1)

    cs_precip = ml.cumsum(ml.where(valid_hour, precip, zero), axis=1)
    cs_valid = ml.cumsum(valid_f, axis=1)

    # Roll 3-hour precipitation (shift and compute difference)
    if ml.BACKEND == "pytorch":
        roll3_precip = cs_precip[:, 2:] - ml.pad(cs_precip[:, :-3], (1, 0))
        roll3_valid = (cs_valid[:, 2:] - ml.pad(cs_valid[:, :-3], (1, 0))) >= 2.999
    else:
        roll3_precip = cs_precip[:, 2:] - ml.pad(cs_precip[:, :-3], ((0, 0), (1, 0)))
        roll3_valid = (cs_valid[:, 2:] - ml.pad(cs_valid[:, :-3], ((0, 0), (1, 0)))) >= 2.999
    
    max_precip_3h = ml.max(ml.where(roll3_valid, roll3_precip, neg), axis=1)

    any_valid_hour = ml.sum(valid_f, axis=1) > 0.0
    any_valid_roll3 = ml.sum(ml.to_dtype(roll3_valid, ml.float32), axis=1) > 0.0

    weather = ml.stack(
        [
            ml.where(any_valid_hour, max_gust, zero),
            ml.where(any_valid_hour, max_precip, zero),
            ml.where(any_valid_roll3, max_precip_3h, zero),
            ml.sum(ml.to_dtype((gust >= 20.0) & valid_hour, ml.float32), axis=1),
            ml.sum(ml.to_dtype((gust >= 25.0) & valid_hour, ml.float32), axis=1),
            ml.sum(ml.to_dtype((gust >= 30.0) & valid_hour, ml.float32), axis=1),
        ],
        axis=1,
    )
    return AggregatedStorm(
        storm_id=storm_batch.storm_id,
        storm_name=storm_batch.storm_name,
        weather=_as_numpy(weather, dtype=np.float32),
        outage_sum=_as_numpy(outage_sum, dtype=np.float32),
        outage_mask_any=_as_numpy(outage_mask_any, dtype=bool),
    )

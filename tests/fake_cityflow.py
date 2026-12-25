"""Minimal CityFlow API stub used only by local unit tests (no engine binary)."""

from __future__ import annotations

import json
import math
import os
from typing import Any


class Engine:
    def __init__(self, cfg_path: str, thread_num: int = 1) -> None:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        self.dir = cfg["dir"]
        with open(os.path.join(self.dir, cfg["roadnetFile"]), encoding="utf-8") as f:
            rn = json.load(f)
        self.t = 0
        self.phase: dict[str, int] = {}
        self.road_len: dict[str, float] = {}
        self.lane_roads: dict[str, str] = {}
        self.road_lanes: dict[str, list[str]] = {}
        self.road_end: dict[str, str] = {}
        self.road_start: dict[str, str] = {}
        self.virtual: set[str] = set()
        self.phase_lanes: dict[tuple[str, int], set[str]] = {}
        self.entry_lanes: list[str] = []

        for road in rn.get("roads", []):
            rid = str(road["id"])
            pts = road.get("points", [])
            seg = sum(
                math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(pts[:-1], pts[1:])
            )
            self.road_len[rid] = max(1.0, seg)
            lanes = [f"{rid}_{i}" for i in range(len(road.get("lanes", [])))]
            self.road_lanes[rid] = lanes
            for lane in lanes:
                self.lane_roads[lane] = rid
            self.road_start[rid] = str(road.get("startIntersection", ""))
            self.road_end[rid] = str(road.get("endIntersection", ""))

        for inter in rn.get("intersections", []):
            iid = str(inter["id"])
            if inter.get("virtual", False):
                self.virtual.add(iid)
                continue
            self.phase[iid] = -1
            rlinks = inter.get("roadLinks", [])
            for p_idx, ph in enumerate(inter.get("trafficLight", {}).get("lightphases", [])):
                lanes: set[str] = set()
                for rl_idx in ph.get("availableRoadLinks", []):
                    rl = rlinks[rl_idx]
                    for ll in rl["laneLinks"]:
                        lanes.add(f"{rl['startRoad']}_{ll['startLaneIndex']}")
                self.phase_lanes[(iid, p_idx)] = lanes

        for rid, lanes in self.road_lanes.items():
            if self.road_start[rid] in self.virtual and self.road_end[rid] not in self.virtual:
                self.entry_lanes.extend(lanes)

        self.vehicles: dict[str, dict[str, Any]] = {}
        self.arrive: dict[str, int] = {}
        self.trips: list[float] = []
        self.next_id = 0

    # ---- control ----
    def set_tl_phase(self, iid: str, phase_idx: int) -> None:
        self.phase[iid] = int(phase_idx)

    # ---- queries ----
    def _lane_vehicles(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {
            lane: [] for lanes in self.road_lanes.values() for lane in lanes
        }
        for vid, v in self.vehicles.items():
            out[v["lane"]].append(vid)
        return out

    def get_lane_vehicles(self) -> dict[str, list[str]]:
        return self._lane_vehicles()

    def get_lane_waiting_vehicle_count(self) -> dict[str, int]:
        out = {lane: 0 for lanes in self.road_lanes.values() for lane in lanes}
        for v in self.vehicles.values():
            if v["speed"] < 0.1:
                out[v["lane"]] += 1
        return out

    def get_vehicle_distance(self) -> dict[str, float]:
        return {vid: v["dist"] for vid, v in self.vehicles.items()}

    def get_vehicle_speed(self) -> dict[str, float]:
        return {vid: v["speed"] for vid, v in self.vehicles.items()}

    def get_vehicles(self, include_waiting: bool = False) -> list[str]:
        return list(self.vehicles.keys())

    def get_average_travel_time(self) -> float:
        return float(sum(self.trips) / len(self.trips)) if self.trips else 0.0

    # ---- dynamics ----
    def _is_green(self, lane: str) -> bool:
        rid = self.lane_roads[lane]
        iid = self.road_end[rid]
        if iid in self.virtual:
            return True
        p = self.phase.get(iid, -1)
        return lane in self.phase_lanes.get((iid, p), set())

    def next_step(self) -> None:
        self.t += 1
        if self.t % 4 == 0:
            for lane in self.entry_lanes:
                if (self.t // 4 + len(self.vehicles)) % 3 != 0:
                    vid = f"veh_{self.next_id}"
                    self.next_id += 1
                    self.vehicles[vid] = {"lane": lane, "dist": 0.0, "speed": 6.0}
                    self.arrive[vid] = self.t
        for vid in list(self.vehicles.keys()):
            v = self.vehicles[vid]
            rid = self.lane_roads[v["lane"]]
            if self._is_green(v["lane"]):
                v["speed"] = 6.0
            else:
                v["speed"] = max(0.0, v["speed"] - 3.0)
            v["dist"] += v["speed"]
            if v["dist"] >= self.road_len[rid]:
                self.trips.append(float(self.t - self.arrive[vid]))
                del self.vehicles[vid]

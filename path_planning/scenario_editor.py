#!/usr/bin/env python3
"""Interactive top-down scenario editor for the multi-agent planner."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageTk

from planning_core import (
    DEFAULT_MAX_CELLS,
    cell_to_world,
    erode_for_circle,
    load_floor,
    nearest_valid,
    rasterize,
    world_to_cell,
)


Point = tuple[float, float]

LOCOMOTION_STYLES = (
    "walk",
    "slow_walk",
    "hand_crawling",
    "walk_boxing",
    "elbow_crawling",
    "stealth_walk",
    "injured_walk",
    "walk_stealth",
    "walk_happy_dance",
    "walk_zombie",
    "walk_gun",
    "walk_scared",
    "walk_left",
    "walk_right",
)
DEFAULT_LOCOMOTION_STYLE = "walk"

AGENT_COLORS = (
    "#d83a32",
    "#2877d4",
    "#249454",
    "#dc8a16",
    "#8a4db8",
    "#139aa5",
    "#c94c8a",
    "#727c2d",
)

SETTING_DEFAULTS = {
    "clearance": "0.12",
    "person_clearance": "0.08",
    "g1_minimum_radius": "0.25",
    "motionbricks_safety_padding": "0.08",
    "clearance_preference_weight": "0.75",
    "resolution": "0.25",
    "time_step": "0.10",
    "neighbor_distance": "5.0",
    "time_horizon": "5.0",
    "waypoint_tolerance": "0.0",
    "goal_tolerance": "0.0",
    "max_simulation_time": "600.0",
    "deadlock_timeout": "15.0",
    "snap_distance": "1.0",
    "max_cells": str(DEFAULT_MAX_CELLS),
    "angular_samples": "24",
}


@dataclass
class AgentInput:
    id: str
    radius: float = 0.25
    speed: float = 1.0
    start: Point | None = None
    goal: Point | None = None
    locomotion_style: str = DEFAULT_LOCOMOTION_STYLE


def make_agents(count: int) -> list[AgentInput]:
    if count <= 0:
        raise ValueError("人物数量必须大于 0。")
    return [AgentInput(id=f"person_{index + 1}") for index in range(count)]


def portable_model_path(model_path: Path, scenario_path: Path) -> str:
    """Prefer a scenario-relative model path when both files share a drive."""
    model_path = model_path.resolve()
    try:
        return os.path.relpath(model_path, scenario_path.parent.resolve())
    except ValueError:
        return str(model_path)


def normalize_scenario_path(path: Path) -> Path:
    """Accept either a JSON file path or a directory for the scenario output."""
    if path.exists() and path.is_dir():
        return path / "scenario.json"
    if path.suffix.lower() != ".json":
        return path / "scenario.json"
    return path


def build_scenario_document(
    model_path: Path,
    scenario_path: Path,
    agents: list[AgentInput],
    settings: dict[str, float | int],
    *,
    mesh_path: str = "",
    usdcat: str = "",
) -> dict[str, Any]:
    if not model_path.is_file():
        raise RuntimeError(f"模型文件不存在：{model_path}")
    if not agents:
        raise RuntimeError("至少需要一个人物。")
    ids = [agent.id.strip() for agent in agents]
    if any(not agent_id for agent_id in ids) or len(ids) != len(set(ids)):
        raise RuntimeError("人物 ID 必须非空且不能重复。")
    if any(agent.radius <= 0 or agent.speed <= 0 for agent in agents):
        raise RuntimeError("每个人的半径和恒定速度都必须大于 0。")
    if any(agent.start is None or agent.goal is None for agent in agents):
        raise RuntimeError("每个人都必须在地图上设置起点和终点。")

    document: dict[str, Any] = {
        "usd_file": portable_model_path(model_path, scenario_path),
        "agent_count": len(agents),
        "agents": [
            {
                "id": agent.id,
                "radius": agent.radius,
                "start": list(agent.start or ()),
                "goal": list(agent.goal or ()),
                "speed": agent.speed,
                "locomotion_style": agent.locomotion_style,
            }
            for agent in agents
        ],
        **settings,
    }
    if mesh_path.strip():
        document["mesh_path"] = mesh_path.strip()
    if usdcat.strip():
        document["usdcat"] = usdcat.strip()
    return document


class ScenarioEditor:
    def __init__(self, root: Any) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.root = root
        self.root.title("多人路径规划场景编辑器")
        self.root.minsize(1050, 720)

        self.model_var = tk.StringVar()
        self.mesh_var = tk.StringVar()
        self.usdcat_var = tk.StringVar()
        self.agent_count_var = tk.StringVar(value="2")
        self.agent_id_var = tk.StringVar()
        self.radius_var = tk.StringVar()
        self.speed_var = tk.StringVar()
        self.locomotion_style_var = tk.StringVar(value=DEFAULT_LOCOMOTION_STYLE)
        self.mode_var = tk.StringVar(value="start")
        self.scenario_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.status_var = tk.StringVar(value="请选择 USD/USDC 模型，然后加载地图。")
        self.setting_vars = {name: tk.StringVar(value=value) for name, value in SETTING_DEFAULTS.items()}

        self.agents = make_agents(2)
        self.current_agent_index = 0
        self.floor: Any | None = None
        self.walkable: np.ndarray | None = None
        self.origin: np.ndarray | None = None
        self.map_resolution = 0.0
        self.safe_cache: dict[float, np.ndarray] = {}
        self.photo: ImageTk.PhotoImage | None = None
        self.display_scale = 1.0
        self.display_offset = (0.0, 0.0)
        self.loading = False

        self._build_ui()
        self._refresh_agent_tree()
        self._select_agent(0)

    def _build_ui(self) -> None:
        tk, ttk = self.tk, self.ttk
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        source = ttk.Frame(self.root, padding=(10, 10, 10, 6))
        source.grid(row=0, column=0, sticky="ew")
        source.columnconfigure(1, weight=1)
        ttk.Label(source, text="模型").grid(row=0, column=0, sticky="w", padx=(0, 6))
        ttk.Entry(source, textvariable=self.model_var).grid(row=0, column=1, sticky="ew")
        ttk.Button(source, text="选择模型", command=self._browse_model).grid(row=0, column=2, padx=(6, 0))
        ttk.Button(source, text="打开配置", command=self._open_scenario).grid(row=0, column=3, padx=(6, 0))
        ttk.Button(source, text="加载地图", command=self._load_map).grid(row=0, column=4, padx=(6, 0))

        panes = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        panes.grid(row=1, column=0, sticky="nsew", padx=10)
        sidebar = ttk.Frame(panes, padding=(0, 0, 10, 0))
        map_frame = ttk.Frame(panes)
        panes.add(sidebar, weight=0)
        panes.add(map_frame, weight=1)

        count_row = ttk.Frame(sidebar)
        count_row.pack(fill="x", pady=(0, 6))
        ttk.Label(count_row, text="人物数量").pack(side="left")
        ttk.Spinbox(count_row, from_=1, to=1000, width=6, textvariable=self.agent_count_var).pack(side="left", padx=6)
        ttk.Button(count_row, text="应用", command=self._apply_agent_count).pack(side="left")

        self.agent_tree = ttk.Treeview(
            sidebar,
            columns=("radius", "speed", "style", "start", "goal"),
            show="tree headings",
            height=9,
            selectmode="browse",
        )
        self.agent_tree.heading("#0", text="ID")
        self.agent_tree.heading("radius", text="半径")
        self.agent_tree.heading("speed", text="恒定速度")
        self.agent_tree.heading("style", text="姿态")
        self.agent_tree.heading("start", text="起点")
        self.agent_tree.heading("goal", text="终点")
        self.agent_tree.column("#0", width=85)
        self.agent_tree.column("radius", width=55, anchor="center")
        self.agent_tree.column("speed", width=55, anchor="center")
        self.agent_tree.column("style", width=85, anchor="center")
        self.agent_tree.column("start", width=45, anchor="center")
        self.agent_tree.column("goal", width=45, anchor="center")
        self.agent_tree.pack(fill="x")
        self.agent_tree.bind("<<TreeviewSelect>>", self._on_agent_selected)

        editor = ttk.LabelFrame(sidebar, text="当前人物", padding=8)
        editor.pack(fill="x", pady=8)
        editor.columnconfigure(1, weight=1)
        for row, (label, variable) in enumerate(
            (("ID", self.agent_id_var), ("圆形半径", self.radius_var), ("恒定速度", self.speed_var))
        ):
            ttk.Label(editor, text=label).grid(row=row, column=0, sticky="w", pady=2)
            ttk.Entry(editor, textvariable=variable, width=16).grid(row=row, column=1, sticky="ew", padx=(6, 0), pady=2)
        style_row = 3
        ttk.Label(editor, text="行走姿态").grid(row=style_row, column=0, sticky="w", pady=2)
        ttk.Combobox(
            editor,
            textvariable=self.locomotion_style_var,
            values=LOCOMOTION_STYLES,
            state="readonly",
            width=14,
        ).grid(row=style_row, column=1, sticky="ew", padx=(6, 0), pady=2)
        ttk.Button(editor, text="应用人物参数", command=self._apply_current_agent).grid(
            row=4, column=0, columnspan=2, sticky="ew", pady=(6, 2)
        )
        modes = ttk.Frame(editor)
        modes.grid(row=5, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Radiobutton(modes, text="设置起点", variable=self.mode_var, value="start").pack(side="left")
        ttk.Radiobutton(modes, text="设置终点", variable=self.mode_var, value="goal").pack(side="left", padx=(10, 0))

        settings = ttk.LabelFrame(sidebar, text="规划参数", padding=8)
        settings.pack(fill="both", expand=True)
        labels = {
            "resolution": "栅格分辨率",
            "clearance": "障碍物容差",
            "person_clearance": "人物间容差",
            "snap_distance": "点位吸附距离",
            "time_step": "时间步长",
            "neighbor_distance": "邻居距离",
            "time_horizon": "预测时间",
            "waypoint_tolerance": "路标容差",
            "goal_tolerance": "终点容差",
            "max_simulation_time": "最长仿真时间",
            "deadlock_timeout": "僵局时间",
            "angular_samples": "方向采样数",
            "max_cells": "最大栅格数",
        }
        labels["g1_minimum_radius"] = "G1 minimum radius"
        labels["motionbricks_safety_padding"] = "MB tracking margin"
        labels["clearance_preference_weight"] = "Route clearance preference"
        rows_per_group = 7
        for index, name in enumerate(labels):
            row = index % rows_per_group
            column = (index // rows_per_group) * 2
            ttk.Label(settings, text=labels[name]).grid(row=row, column=column, sticky="w", pady=1)
            ttk.Entry(settings, textvariable=self.setting_vars[name], width=10).grid(
                row=row, column=column + 1, sticky="e", padx=(8, 12 if column == 0 else 0), pady=1
            )
        settings.columnconfigure(1, weight=1)
        settings.columnconfigure(3, weight=1)

        map_frame.columnconfigure(0, weight=1)
        map_frame.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(map_frame, background="#25282b", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Button-1>", self._on_map_click)
        self.canvas.bind("<Configure>", lambda _event: self._draw_map())

        optional = ttk.Frame(map_frame)
        optional.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        optional.columnconfigure(1, weight=1)
        ttk.Label(optional, text="地板 Mesh（可选）").grid(row=0, column=0, sticky="w")
        ttk.Entry(optional, textvariable=self.mesh_var).grid(row=0, column=1, sticky="ew", padx=(6, 0))
        ttk.Label(optional, text="usdcat（可选）").grid(row=1, column=0, sticky="w")
        ttk.Entry(optional, textvariable=self.usdcat_var).grid(row=1, column=1, sticky="ew", padx=(6, 0))

        bottom = ttk.Frame(self.root, padding=10)
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.columnconfigure(1, weight=1)
        ttk.Label(bottom, text="配置文件").grid(row=0, column=0, sticky="w")
        ttk.Entry(bottom, textvariable=self.scenario_var).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(bottom, text="选择", command=self._choose_scenario_path).grid(row=0, column=2)
        ttk.Label(bottom, text="输出目录").grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Entry(bottom, textvariable=self.output_var).grid(row=1, column=1, sticky="ew", padx=6, pady=(4, 0))
        ttk.Button(bottom, text="选择", command=self._choose_output_path).grid(row=1, column=2, pady=(4, 0))
        actions = ttk.Frame(bottom)
        actions.grid(row=0, column=3, rowspan=2, padx=(10, 0))
        ttk.Button(actions, text="保存配置", command=self._save_scenario).pack(fill="x")
        ttk.Button(actions, text="规划并可视化", command=self._run_planner).pack(fill="x", pady=(4, 0))
        ttk.Label(bottom, textvariable=self.status_var).grid(row=2, column=0, columnspan=4, sticky="w", pady=(7, 0))

    def _browse_model(self) -> None:
        from tkinter import filedialog

        selected = filedialog.askopenfilename(
            title="选择场景模型",
            filetypes=(("OpenUSD", "*.usd *.usda *.usdc"), ("所有文件", "*.*")),
        )
        if selected:
            self.model_var.set(selected)

    def _choose_scenario_path(self) -> str:
        from tkinter import filedialog

        selected = filedialog.asksaveasfilename(
            title="保存场景配置",
            defaultextension=".json",
            filetypes=(("JSON", "*.json"),),
        )
        if selected:
            self.scenario_var.set(selected)
            if not self.output_var.get().strip():
                self.output_var.set(str(Path(selected).parent / "multi_output"))
        return selected

    def _choose_output_path(self) -> str:
        from tkinter import filedialog

        selected = filedialog.askdirectory(title="选择规划输出目录")
        if selected:
            self.output_var.set(selected)
        return selected

    def _format_point(self, point: Point | None) -> str:
        return "已设" if point is not None else "未设"

    def _refresh_agent_tree(self) -> None:
        selected = self.current_agent_index
        self.agent_tree.delete(*self.agent_tree.get_children())
        for index, agent in enumerate(self.agents):
            self.agent_tree.insert(
                "",
                "end",
                iid=str(index),
                text=agent.id,
                values=(
                    f"{agent.radius:g}",
                    f"{agent.speed:g}",
                    agent.locomotion_style,
                    self._format_point(agent.start),
                    self._format_point(agent.goal),
                ),
            )
        if self.agents:
            selected = min(selected, len(self.agents) - 1)
            self.agent_tree.selection_set(str(selected))
            self.agent_tree.focus(str(selected))

    def _select_agent(self, index: int) -> None:
        self.current_agent_index = index
        agent = self.agents[index]
        self.agent_id_var.set(agent.id)
        self.radius_var.set(f"{agent.radius:g}")
        self.speed_var.set(f"{agent.speed:g}")
        self.locomotion_style_var.set(agent.locomotion_style)
        self._draw_map()

    def _on_agent_selected(self, _event: Any) -> None:
        selection = self.agent_tree.selection()
        if selection:
            self._select_agent(int(selection[0]))

    def _commit_current_agent(self) -> None:
        agent_id = self.agent_id_var.get().strip()
        locomotion_style = self.locomotion_style_var.get().strip() or DEFAULT_LOCOMOTION_STYLE
        if locomotion_style not in LOCOMOTION_STYLES:
            raise RuntimeError(f"不支持的行走姿态：{locomotion_style}")
        try:
            radius = float(self.radius_var.get())
            speed = float(self.speed_var.get())
        except ValueError as error:
            raise RuntimeError("人物半径和恒定速度必须是数字。") from error
        if not agent_id:
            raise RuntimeError("人物 ID 不能为空。")
        if any(index != self.current_agent_index and agent.id == agent_id for index, agent in enumerate(self.agents)):
            raise RuntimeError(f"人物 ID 重复：{agent_id}")
        if not math.isfinite(radius) or radius <= 0 or not math.isfinite(speed) or speed <= 0:
            raise RuntimeError("人物半径和恒定速度必须是有限正数。")
        agent = self.agents[self.current_agent_index]
        agent.id = agent_id
        agent.radius = radius
        agent.speed = speed
        agent.locomotion_style = locomotion_style

    def _apply_current_agent(self) -> None:
        try:
            self._commit_current_agent()
            self.safe_cache.clear()
            self._refresh_agent_tree()
            self._draw_map()
            self.status_var.set("人物参数已更新；地图不变，圆圈和可选点位会按新半径刷新。")
        except RuntimeError as error:
            self._show_error(error)

    def _apply_agent_count(self) -> None:
        from tkinter import messagebox

        try:
            self._commit_current_agent()
            count = int(self.agent_count_var.get())
            if count <= 0:
                raise ValueError
        except (RuntimeError, ValueError):
            self._show_error(RuntimeError("人物数量必须是正整数，并且当前人物参数必须有效。"))
            return
        if count < len(self.agents) and any(agent.start or agent.goal for agent in self.agents[count:]):
            if not messagebox.askyesno("减少人物", "被删除的人物已经设置了点位，确认继续吗？"):
                return
        if count > len(self.agents):
            existing_ids = {agent.id for agent in self.agents}
            next_number = 1
            while len(self.agents) < count:
                while f"person_{next_number}" in existing_ids:
                    next_number += 1
                new_agent = AgentInput(id=f"person_{next_number}")
                self.agents.append(new_agent)
                existing_ids.add(new_agent.id)
        else:
            self.agents = self.agents[:count]
        self.current_agent_index = min(self.current_agent_index, count - 1)
        self.safe_cache.clear()
        self._refresh_agent_tree()
        self._select_agent(self.current_agent_index)

    def _read_settings(self) -> dict[str, float | int]:
        integer_names = {"max_cells", "angular_samples"}
        settings: dict[str, float | int] = {}
        for name, variable in self.setting_vars.items():
            try:
                settings[name] = int(variable.get()) if name in integer_names else float(variable.get())
            except ValueError as error:
                raise RuntimeError(f"参数 {name} 必须是数字。") from error
        positive = {
            "resolution",
            "time_step",
            "neighbor_distance",
            "time_horizon",
            "max_simulation_time",
            "deadlock_timeout",
            "max_cells",
        }
        for name, value in settings.items():
            if not math.isfinite(float(value)) or (float(value) <= 0 if name in positive else float(value) < 0):
                raise RuntimeError(f"参数 {name} 的数值范围无效。")
        if int(settings["angular_samples"]) < 8:
            raise RuntimeError("方向采样数 angular_samples 不能小于 8。")
        return settings

    def _model_path(self) -> Path:
        value = self.model_var.get().strip()
        if not value:
            raise RuntimeError("请先选择 USD/USDC 模型文件。")
        path = Path(value).expanduser()
        if not path.is_file():
            raise RuntimeError(f"模型文件不存在：{path}")
        return path.resolve()

    def _run_background(self, work: Callable[[], Any], complete: Callable[[Any], None]) -> None:
        if self.loading:
            return
        self.loading = True

        def runner() -> None:
            try:
                result = work()
            except Exception as error:  # UI boundary: display dependency and model errors uniformly.
                self.root.after(0, lambda caught=error: self._background_failed(caught))
            else:
                self.root.after(0, lambda value=result: self._background_complete(value, complete))

        threading.Thread(target=runner, daemon=True).start()

    def _background_failed(self, error: Exception) -> None:
        self.loading = False
        self._show_error(error)

    def _background_complete(self, result: Any, complete: Callable[[Any], None]) -> None:
        self.loading = False
        complete(result)

    def _load_map(self) -> None:
        try:
            self._commit_current_agent()
            settings = self._read_settings()
            model_path = self._model_path()
            mesh_path = self.mesh_var.get().strip() or None
            usdcat = self.usdcat_var.get().strip() or None
        except RuntimeError as error:
            self._show_error(error)
            return
        self.status_var.set("正在读取模型并生成俯视可行走地图……")

        def work() -> tuple[Any, np.ndarray, np.ndarray, float, float]:
            floor = load_floor(model_path, mesh_path, usdcat)
            resolution = float(settings["resolution"])
            padding = resolution
            walkable, origin = rasterize(floor.triangles, resolution, padding, int(settings["max_cells"]))
            return floor, walkable, origin, resolution, padding

        def complete(result: tuple[Any, np.ndarray, np.ndarray, float, float]) -> None:
            self.floor, self.walkable, self.origin, self.map_resolution, _padding = result
            self.safe_cache.clear()
            self._draw_map()
            axes = "/".join(self.floor.horizontal_axes)
            self.status_var.set(f"地图已加载：{self.walkable.shape[1]} × {self.walkable.shape[0]} 格，坐标轴 {axes}。")

        self._run_background(work, complete)

    def _draw_map(self) -> None:
        self.canvas.delete("all")
        if self.walkable is None or self.origin is None:
            self.canvas.create_text(
                max(20, self.canvas.winfo_width() / 2),
                max(20, self.canvas.winfo_height() / 2),
                text="加载模型后，在这里点击设置人物起点和终点",
                fill="#e6e8e6",
            )
            return
        height, width = self.walkable.shape
        canvas_width = max(200, self.canvas.winfo_width())
        canvas_height = max(200, self.canvas.winfo_height())
        scale = min((canvas_width - 20) / width, (canvas_height - 20) / height)
        display_width = max(1, round(width * scale))
        display_height = max(1, round(height * scale))
        offset_x = (canvas_width - display_width) / 2
        offset_y = (canvas_height - display_height) / 2

        pixels = np.empty((height, width, 3), dtype=np.uint8)
        pixels[:] = (45, 48, 51)
        pixels[self.walkable] = (239, 241, 238)
        source = Image.fromarray(pixels[::-1], mode="RGB")
        resized = source.resize((display_width, display_height), Image.Resampling.NEAREST)
        self.photo = ImageTk.PhotoImage(resized)
        self.canvas.create_image(offset_x, offset_y, image=self.photo, anchor="nw")
        self.display_scale = display_width / width
        self.display_offset = (offset_x, offset_y)

        for index, agent in enumerate(self.agents):
            color = AGENT_COLORS[index % len(AGENT_COLORS)]
            for kind, point in (("S", agent.start), ("G", agent.goal)):
                if point is None:
                    continue
                x, y = self._world_to_canvas(point)
                radius = max(3.0, agent.radius / self.map_resolution * self.display_scale)
                width_px = 3 if index == self.current_agent_index else 2
                if kind == "S":
                    self.canvas.create_oval(
                        x - radius,
                        y - radius,
                        x + radius,
                        y + radius,
                        fill=color,
                        outline=color,
                        width=width_px,
                    )
                else:
                    self.canvas.create_oval(
                        x - radius,
                        y - radius,
                        x + radius,
                        y + radius,
                        fill="",
                        outline=color,
                        width=width_px,
                        dash=(5, 3),
                    )
                self.canvas.create_text(x, y, text=f"{index + 1}{kind}", fill="#111315" if kind == "S" else color)

    def _world_to_canvas(self, point: Point) -> tuple[float, float]:
        assert self.walkable is not None and self.origin is not None
        column = (point[0] - float(self.origin[0])) / self.map_resolution
        row = (point[1] - float(self.origin[1])) / self.map_resolution
        return (
            self.display_offset[0] + column * self.display_scale,
            self.display_offset[1] + (self.walkable.shape[0] - row) * self.display_scale,
        )

    def _canvas_to_world(self, x: float, y: float) -> Point:
        assert self.walkable is not None and self.origin is not None
        column = (x - self.display_offset[0]) / self.display_scale
        row = self.walkable.shape[0] - (y - self.display_offset[1]) / self.display_scale
        if not (0 <= column < self.walkable.shape[1] and 0 <= row < self.walkable.shape[0]):
            raise RuntimeError("点击位置在地图显示范围外。")
        return (
            float(self.origin[0]) + column * self.map_resolution,
            float(self.origin[1]) + row * self.map_resolution,
        )

    def _on_map_click(self, event: Any) -> None:
        if self.walkable is None or self.origin is None:
            self._show_error(RuntimeError("请先加载地图。"))
            return
        try:
            self._commit_current_agent()
            settings = self._read_settings()
            if abs(float(settings["resolution"]) - self.map_resolution) > 1e-12:
                raise RuntimeError("栅格分辨率已改变，请重新加载地图后再设置点位。")
            agent = self.agents[self.current_agent_index]
            raw_point = self._canvas_to_world(event.x, event.y)
            key = round(
                max(agent.radius, float(settings["g1_minimum_radius"]))
                + float(settings["clearance"])
                + float(settings["motionbricks_safety_padding"]),
                12,
            )
            if key not in self.safe_cache:
                self.safe_cache[key] = erode_for_circle(self.walkable, key, self.map_resolution)
            valid = self.safe_cache[key]
            cell = world_to_cell(raw_point, self.origin, self.map_resolution, valid.shape)
            cell = nearest_valid(valid, cell, float(settings["snap_distance"]), self.map_resolution)
            point = cell_to_world(cell, self.origin, self.map_resolution)
            if self.mode_var.get() == "start":
                agent.start = point
                next_mode = "终点"
                self.mode_var.set("goal")
            else:
                agent.goal = point
                next_mode = "起点"
                self.mode_var.set("start")
            self._refresh_agent_tree()
            self._draw_map()
            self.status_var.set(f"{agent.id} 点位已设置为 [{point[0]:.3f}, {point[1]:.3f}]；下一次点击设置{next_mode}。")
        except RuntimeError as error:
            self._show_error(error)

    def _scenario_document(self, scenario_path: Path) -> dict[str, Any]:
        self._commit_current_agent()
        return build_scenario_document(
            self._model_path(),
            scenario_path,
            self.agents,
            self._read_settings(),
            mesh_path=self.mesh_var.get(),
            usdcat=self.usdcat_var.get(),
        )

    def _save_scenario(self) -> Path | None:
        value = self.scenario_var.get().strip() or self._choose_scenario_path()
        if not value:
            return None
        path = normalize_scenario_path(Path(value).expanduser())
        try:
            document = self._scenario_document(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
            self.scenario_var.set(str(path.resolve()))
            if not self.output_var.get().strip():
                self.output_var.set(str(path.resolve().parent / "multi_output"))
            self.status_var.set(f"配置已保存：{path.resolve()}")
            return path.resolve()
        except (OSError, RuntimeError) as error:
            self._show_error(error)
            return None

    def _run_planner(self) -> None:
        scenario_path = self._save_scenario()
        if scenario_path is None:
            return
        output_value = self.output_var.get().strip() or self._choose_output_path()
        if not output_value:
            return
        output = Path(output_value).expanduser().resolve()
        script_dir = Path(__file__).resolve().parent
        self.status_var.set("正在规划路径；完成后会自动生成总览图和动画……")

        def work() -> str:
            output.mkdir(parents=True, exist_ok=True)
            planner = subprocess.run(
                [sys.executable, str(script_dir / "plan_multi.py"), "--scenario", str(scenario_path), "--output", str(output)],
                cwd=script_dir,
                text=True,
                capture_output=True,
                check=False,
            )
            paths_json = output / "paths.json"
            visualizer_output = ""
            if paths_json.is_file():
                visualizer = subprocess.run(
                    [sys.executable, str(script_dir / "visualize_multi.py"), "--path", str(paths_json), "--output", str(output)],
                    cwd=script_dir,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                visualizer_output = (visualizer.stdout + "\n" + visualizer.stderr).strip()
                if visualizer.returncode:
                    raise RuntimeError(f"路径已输出，但可视化失败：\n{visualizer_output}")
            if planner.returncode:
                details = (planner.stdout + "\n" + planner.stderr).strip()
                raise RuntimeError(f"规划未成功：\n{details}")
            return (planner.stdout + "\n" + visualizer_output).strip()

        def complete(_result: str) -> None:
            self.output_var.set(str(output))
            self.status_var.set(f"规划与可视化完成：{output}")

        self._run_background(work, complete)

    def _open_scenario(self) -> None:
        from tkinter import filedialog

        selected = filedialog.askopenfilename(title="打开场景配置", filetypes=(("JSON", "*.json"),))
        if not selected:
            return
        path = Path(selected)
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            raw_model = Path(str(data["usd_file"]))
            if not raw_model.is_absolute():
                raw_model = path.parent / raw_model
            raw_agents = data["agents"]
            if not isinstance(raw_agents, list) or not raw_agents:
                raise RuntimeError("配置中的 agents 必须是非空数组。")
            agents = []
            for index, item in enumerate(raw_agents):
                style = str(item.get("locomotion_style", DEFAULT_LOCOMOTION_STYLE))
                if style not in LOCOMOTION_STYLES:
                    style = DEFAULT_LOCOMOTION_STYLE
                agents.append(
                    AgentInput(
                        id=str(item.get("id", f"person_{index + 1}")),
                        radius=float(item["radius"]),
                        speed=float(item.get("speed", item.get("max_speed"))),
                        start=tuple(float(value) for value in item["start"]),
                        goal=tuple(float(value) for value in item["goal"]),
                        locomotion_style=style,
                    )
                )
            self.model_var.set(str(raw_model.resolve()))
            self.mesh_var.set(str(data.get("mesh_path", "")))
            self.usdcat_var.set(str(data.get("usdcat", "")))
            for name, default in SETTING_DEFAULTS.items():
                self.setting_vars[name].set(str(data.get(name, default)))
            self.agents = agents
            self.agent_count_var.set(str(len(agents)))
            self.current_agent_index = 0
            self.scenario_var.set(str(path.resolve()))
            self.output_var.set(str(path.resolve().parent / "multi_output"))
            self._refresh_agent_tree()
            self._select_agent(0)
            self._load_map()
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError, RuntimeError) as error:
            self._show_error(RuntimeError(f"无法打开配置：{error}"))

    def _show_error(self, error: Exception) -> None:
        from tkinter import messagebox

        self.status_var.set(str(error))
        messagebox.showerror("操作失败", str(error))


def main() -> int:
    try:
        import tkinter as tk
    except ImportError as error:
        print("ERROR: tkinter is required. Install the Tk package for your Python distribution.", file=sys.stderr)
        raise SystemExit(1) from error
    root = tk.Tk()
    ScenarioEditor(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

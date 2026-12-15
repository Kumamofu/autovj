"""autovj desktop GUI — no commands to remember.

Double-click the bundled "autovj GUI.app" (or run ``autovj-gui``) and pick:
source (demo/mic/file), optional prompt, NDI toggle — then press 再生.
The exact CLI command being run is always shown at the bottom, so the GUI
doubles as a command manual.

The show runs as a child process, so the GUI never dies with the show and
stop is always instant. Inside a frozen bundle the app re-executes itself
with ``--run-cli`` to spawn the real renderer.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

MOTOROLA = "TkDefaultFont"


class AutovjGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue[str] = queue.Queue()

        root.title("autovj GUI")
        root.resizable(False, False)

        pad = {"padx": 10, "pady": 4}
        frm = ttk.Frame(root, padding=10)
        frm.grid(sticky="nsew")

        # ---- source -------------------------------------------------
        src = ttk.LabelFrame(frm, text="① 音源", padding=8)
        src.grid(row=0, column=0, sticky="ew", **pad)
        self.source_mode = tk.StringVar(value="demo")
        for col, (val, label) in enumerate(
            [("demo", "デモ音源"), ("mic", "マイク/デバイス"), ("file", "音声ファイル")]
        ):
            ttk.Radiobutton(src, text=label, value=val, variable=self.source_mode,
                            command=self._mode_changed).grid(row=0, column=col, padx=6)

        dev_row = ttk.Frame(src)
        dev_row.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self.device_var = tk.StringVar()
        self.device_box = ttk.Combobox(dev_row, textvariable=self.device_var,
                                       state="readonly", width=38)
        self.device_box.grid(row=0, column=0)
        ttk.Button(dev_row, text="再検出", width=6, command=self._refresh_devices).grid(
            row=0, column=1, padx=4)
        self._refresh_devices()

        file_row = ttk.Frame(src)
        file_row.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self.file_var = tk.StringVar()
        ttk.Entry(file_row, textvariable=self.file_var, width=42).grid(row=0, column=0)
        ttk.Button(file_row, text="参照…", command=self._pick_file).grid(row=0, column=1, padx=4)
        self._mode_changed()

        # ---- style --------------------------------------------------
        style = ttk.LabelFrame(frm, text="② 雰囲気(空欄で自動)", padding=8)
        style.grid(row=1, column=0, sticky="ew", **pad)
        self.prompt_var = tk.StringVar()
        ttk.Entry(style, textvariable=self.prompt_var, width=58).grid(row=0, column=0)
        ttk.Label(style, text="例: 深夜ネオン街 雨 / BUMP OF CHICKEN").grid(
            row=0, column=1, padx=6)

        opt = ttk.Frame(style)
        opt.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.ndi_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opt, text="NDI配信(OBSへ)", variable=self.ndi_var).grid(row=0, column=0)
        self.ndi_name_var = tk.StringVar(value="autovj")
        ttk.Entry(opt, textvariable=self.ndi_name_var, width=14).grid(row=0, column=1, padx=4)
        ttk.Label(opt, text="切替間隔(拍):").grid(row=0, column=2, padx=(12, 2))
        self.cadence_var = tk.IntVar(value=8)
        ttk.Spinbox(opt, from_=0, to=32, textvariable=self.cadence_var, width=4).grid(row=0, column=3)
        ttk.Label(opt, text="フェード(秒):").grid(row=0, column=4, padx=(12, 2))
        self.fade_var = tk.DoubleVar(value=0.6)
        ttk.Spinbox(opt, from_=0.0, to=3.0, increment=0.1, textvariable=self.fade_var, width=5).grid(
            row=0, column=5)

        # ---- presets -------------------------------------------------
        pre = ttk.LabelFrame(frm, text="③ よく使う設定(①②を自動で埋めます)", padding=8)
        pre.grid(row=2, column=0, sticky="ew", **pad)
        ttk.Button(pre, text="▶ とりあえず再生", command=self._p_demo).grid(row=0, column=0, padx=4)
        ttk.Button(pre, text="📺 OBS配信モード", command=self._p_obs).grid(row=0, column=1, padx=4)
        ttk.Button(pre, text="🎧 曲でパーティー", command=self._p_file).grid(row=0, column=2, padx=4)

        # ---- transport ------------------------------------------------
        trans = ttk.Frame(frm)
        trans.grid(row=3, column=0, sticky="ew", **pad)
        self.start_btn = ttk.Button(trans, text="▶  再生", width=14, command=self._toggle)
        self.start_btn.grid(row=0, column=0)
        self.status_var = tk.StringVar(value="停止中")
        ttk.Label(trans, textvariable=self.status_var, width=12).grid(row=0, column=1, padx=8)
        self.fs_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(trans, text="全画面で開く", variable=self.fs_var).grid(row=0, column=2)

        # ---- command preview / log -------------------------------------
        cmdf = ttk.LabelFrame(frm, text="実行されるコマンド(覚えなくていい。見れば分かる)", padding=6)
        cmdf.grid(row=4, column=0, sticky="ew", **pad)
        self.cmd_var = tk.StringVar()
        ttk.Label(cmdf, textvariable=self.cmd_var, font=("Menlo", 10), wraplength=560,
                  foreground="#0a6").grid(row=0, column=0, sticky="ew")
        ttk.Button(cmdf, text="コピー", width=7, command=self._copy_cmd).grid(row=0, column=1, padx=4)

        self.log = tk.Text(frm, height=6, width=76, state="disabled",
                           font=("Menlo", 10), background="#111", foreground="#8f8")
        self.log.grid(row=5, column=0, sticky="ew", **pad)

        ttk.Label(frm, foreground="#666", text=(
            "操作: Space=次のシーン  C=パレット  F=全画面  Q=終了   |   "
            "シーン: bars/scope/rings/kaleido + aurora/caustics/clouds/lava + sakura/bubbles/gears/synthwave/neko"
        )).grid(row=6, column=0, sticky="w")

        for var in (self.source_mode, self.device_var, self.file_var, self.prompt_var,
                    self.ndi_var, self.ndi_name_var, self.cadence_var, self.fade_var,
                    self.fs_var):
            var.trace_add("write", lambda *_: self._update_cmd())
        self._ready = True
        self._update_cmd()
        self._poll()

    # ---- helpers -----------------------------------------------------
    def _refresh_devices(self) -> None:
        try:
            from autovj.audio import list_input_devices

            devs = list_input_devices()
            items = [f"[{d['index']}] {d['name']} ({d['rate']:.0f}Hz)" for d in devs]
            self.device_box["values"] = items
            if items and not self.device_var.get():
                default = next((i for i, d in enumerate(devs) if d["is_default"]), 0)
                self.device_box.current(default)
        except Exception as exc:
            self.device_box["values"] = [f"デバイス取得エラー: {exc}"]

    def _mode_changed(self) -> None:
        m = self.source_mode.get()
        self.device_box.config(state="readonly" if m == "mic" else "disabled")
        self._update_cmd()

    def _pick_file(self) -> None:
        path = filedialog.askopenfilename(
            title="音声ファイルを選ぶ",
            filetypes=[("音声", "*.mp3 *.wav *.flac *.ogg *.m4a"), ("すべて", "*.*")])
        if path:
            self.file_var.set(path)
            self.source_mode.set("file")
            self._mode_changed()

    def _p_demo(self) -> None:
        self.source_mode.set("demo")
        self.prompt_var.set("")
        self.ndi_var.set(False)
        self._mode_changed()

    def _p_obs(self) -> None:
        self.source_mode.set("demo")
        self.ndi_var.set(True)
        self.fs_var.set(True)
        self._mode_changed()

    def _p_file(self) -> None:
        self._pick_file()

    def _build_args(self) -> list[str] | None:
        args = ["--width", "1920", "--height", "1080"]
        m = self.source_mode.get()
        if m == "demo":
            args.append("--demo")
        elif m == "file":
            if not self.file_var.get():
                return None
            args += ["--file", self.file_var.get()]
        else:
            sel = self.device_box.current()
            if sel >= 0 and self.device_var.get():
                args += ["--device", self.device_var.get().strip("[]").split("]")[0]]
        if self.prompt_var.get().strip():
            args += ["--prompt", self.prompt_var.get().strip()]
        if self.ndi_var.get():
            args += ["--ndi", self.ndi_name_var.get() or "autovj"]
        args += ["--scene-cadence", str(int(self.cadence_var.get())),
                 "--fade", f"{float(self.fade_var.get()):.2f}"]
        if self.fs_var.get():
            args.append("--fullscreen")
        return args

    def _update_cmd(self) -> None:
        if not getattr(self, "_ready", False):
            return
        args = self._build_args()
        self.cmd_var.set("autovj " + " ".join(args) if args else "autovj (要: 音声ファイル選択)")

    def _copy_cmd(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(self.cmd_var.get())

    # ---- process control ----------------------------------------------
    def _toggle(self) -> None:
        if self.proc is not None:
            self._stop()
            return
        args = self._build_args()
        if args is None:
            messagebox.showwarning("autovj", "音声ファイルを選んでください")
            return
        if getattr(sys, "frozen", False):
            cmd = [sys.executable, "--run-cli"] + args
        else:
            cmd = [sys.executable, "-m", "autovj"] + args
        env = os.environ.copy()
        env["AUTOVJ_CHILD"] = "1"
        env["PYTHONUNBUFFERED"] = "1"  # stream the child log live
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, env=env, bufsize=1)
        except Exception as exc:
            messagebox.showerror("autovj", f"起動失敗: {exc}")
            return
        self.start_btn.config(text="■  停止")
        self.status_var.set("再生中")
        import threading

        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            self.q.put(line.rstrip())
        code = self.proc.wait()
        self.q.put(f"__EXIT__{code}")

    def _stop(self) -> None:
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.proc = None
        self.start_btn.config(text="▶  再生")
        self.status_var.set("停止中")

    def _poll(self) -> None:
        try:
            while True:
                line = self.q.get_nowait()
                if line.startswith("__EXIT__"):
                    self.log_line(f"[終了 code={line[8:]}]")
                    self._stop()
                else:
                    self.log_line(line)
        except queue.Empty:
            pass
        self.root.after(150, self._poll)

    def log_line(self, line: str) -> None:
        if not line:
            return
        self.log.config(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.config(state="disabled")


def main_gui() -> None:
    root = tk.Tk()
    AutovjGUI(root)
    root.mainloop()


def main() -> int:
    """Entry router: the frozen .app re-executes itself with --run-cli."""
    if "--run-cli" in sys.argv:
        from autovj.__main__ import main as cli_main

        return cli_main([a for a in sys.argv[1:] if a != "--run-cli"])
    if "--verify" in sys.argv:
        root = tk.Tk()
        AutovjGUI(root)  # build the whole widget tree, then bail out
        root.update_idletasks()
        root.destroy()
        print("GUI-OK")
        return 0
    main_gui()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""drone_panel.py -- panel kontrol mandiri (tanpa Unity Editor, tanpa CMD/PowerShell).

Menjalankan skrip di folder tools (eval_ppo, eval_student, collect_expert_data, dagger_train,
summarize_eval) dan mlagents-learn / tensorboard memakai python env 'mlagents'.

Pindai otomatis: cukup tunjuk FOLDER PROYEK UNITY (yang berisi Assets). Panel mencari sendiri folder tools,
config, build .exe terbaru, folder CSV, ONNX expert (DroneState.onnx) dan student.pt di semua lintasan/seed.

Config disimpan di %APPDATA%\\DroneControl\\settings.json (di luar exe), jadi aman saat exe dibangun ulang.
Config lain bisa dipakai lewat:  DroneControl.exe --config "D:\\path\\config.json"

Dibungkus jadi .exe:  pyinstaller --onefile --windowed --name DroneControl drone_panel.py
"""
import codecs
import glob
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from tkinter import filedialog, messagebox, ttk

WIN = os.name == "nt"
BASE = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
NOWIN = subprocess.CREATE_NO_WINDOW if WIN else 0

DEFAULTS = {
    "root": "", "python": "", "conda_env": "mlagents", "tools": "", "config": "", "build": "", "csv_dir": "",
    "track": "3", "seed": "1", "episodes": "50", "laps": "1", "time_scale": "10",
    "yaml": "ppo_track3.yaml", "run_id": "", "init_from": "", "resume": False, "force": False,
    "collect_eps": "50", "collect_out": "data/expert", "collect_noise": "0", "dagger_iters": "5",
    "summary_target": "hasil_eval/ppo",
    "ppo_device": "CPU", "dagger_device": "Auto", "python_ppo": "",
    "ppo_gfx": False, "ppo_gfx_scale": "2",
}


# ------------------------------------------------------------------------ config (di luar exe)
def settings_path():
    for i, a in enumerate(sys.argv):
        if a == "--config" and i + 1 < len(sys.argv):
            return os.path.abspath(sys.argv[i + 1])
    d = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "DroneControl")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "settings.json")


def load_settings(path):
    s = dict(DEFAULTS)
    legacy = os.path.join(BASE, "drone_panel_settings.json")   # versi lama: di sebelah exe
    for p in (path, legacy if not os.path.exists(path) else None):
        if p and os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    s.update({k: v for k, v in json.load(f).items() if k in DEFAULTS})
                break
            except Exception:
                pass
    return s


# ------------------------------------------------------------------------ pemindai proyek
SKIP_DIRS = {"library", "temp", "obj", "logs", ".git", "usersettings", "packagecache", "node_modules", "__pycache__"}
MAX_DEPTH = 9
RUN_RE = re.compile(r"^track(\d)_seed(\d)(.*)$", re.I)


def guess_root(start):
    d = os.path.abspath(start) if start else ""
    for _ in range(8):
        if not d:
            break
        if os.path.isdir(os.path.join(d, "Assets")) and os.path.isdir(os.path.join(d, "ProjectSettings")):
            return d
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return ""


def scan_project(root):
    """Satu kali jalan: kumpulkan folder tools, build .exe, DroneState.onnx, student.pt."""
    res = {"tools": [], "exes": [], "onnx": [], "pt": []}
    root = os.path.abspath(root)
    base_depth = root.rstrip("\\/").count(os.sep)
    for dp, dns, fns in os.walk(root):
        depth = dp.count(os.sep) - base_depth
        dns[:] = [d for d in dns if d.lower() not in SKIP_DIRS] if depth < MAX_DEPTH else []
        low = {f.lower(): f for f in fns}
        if "eval_ppo.py" in low:
            res["tools"].append(dp)
        if "dronestate.onnx" in low:
            res["onnx"].append(os.path.join(dp, low["dronestate.onnx"]))
        if "student.pt" in low:
            res["pt"].append(os.path.join(dp, low["student.pt"]))
        for f in fns:
            if f.lower().endswith(".exe") and "crashhandler" not in f.lower() \
                    and os.path.isdir(os.path.join(dp, os.path.splitext(f)[0] + "_Data")):
                res["exes"].append(os.path.join(dp, f))
    return res


def classify_expert(paths, root):
    """{(track, seed): [ {label, path, ...} ]} -- urutan pertama = pilihan otomatis (_ft > polos > lainnya)."""
    out = {}
    for p in paths:
        m = RUN_RE.match(os.path.basename(os.path.dirname(p)))
        if not m:
            continue
        suf = m.group(3)
        pref = 0 if suf.lower() == "_ft" else (1 if suf == "" else 2)
        out.setdefault((int(m.group(1)), int(m.group(2))), []).append(
            {"label": os.path.relpath(p, root), "path": p, "key": (pref, -os.path.getmtime(p))})
    for lst in out.values():
        lst.sort(key=lambda e: e["key"])
    return out


def classify_student(paths, root):
    """student_final di dagger\\trackT_seedS dipilih lebih dulu; student_iterNN hanya sebagai opsi."""
    out = {}
    for p in paths:
        ck = os.path.basename(os.path.dirname(p))                    # student_final / student_iterNN
        run = os.path.basename(os.path.dirname(os.path.dirname(p)))  # trackT_seedS
        par = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(p)))).lower()
        m = RUN_RE.match(run)
        if not m or par != "dagger":
            continue
        it = re.match(r"^student_iter(\d+)$", ck, re.I)
        if ck.lower() == "student_final":
            rank = 0
        elif it:
            rank = 1000 - int(it.group(1))
        else:
            continue
        pilot = 1 if m.group(3) else 0
        out.setdefault((int(m.group(1)), int(m.group(2))), []).append(
            {"label": os.path.relpath(p, root), "path": p, "key": (pilot, rank, -os.path.getmtime(p))})
    for lst in out.values():
        lst.sort(key=lambda e: e["key"])
    return out


def detect_csv_dir(exe):
    ll = os.path.join(os.path.expanduser("~"), "AppData", "LocalLow")
    if not os.path.isdir(ll):
        return ""
    prod = os.path.splitext(os.path.basename(exe))[0].lower() if exe else ""
    best, best_m = "", 0
    for comp in os.listdir(ll):
        cdir = os.path.join(ll, comp)
        if not os.path.isdir(cdir):
            continue
        for pr in os.listdir(cdir):
            pdir = os.path.join(cdir, pr)
            if not os.path.isdir(pdir):
                continue
            if pr.lower() == prod:
                return pdir
            for f in glob.glob(os.path.join(pdir, "episode_metrics*.csv")):
                if os.path.getmtime(f) > best_m:
                    best, best_m = pdir, os.path.getmtime(f)
    return best


def find_python(env):
    home = os.path.expanduser("~")
    bases = [home, os.path.join(home, "AppData", "Local"), os.environ.get("ProgramData", "C:/ProgramData")]
    if WIN:
        bases += [f"{d}:\\" for d in "DEFGHCIJ"]
    for b in bases:
        for r in ("miniconda3", "anaconda3", "Miniconda3", "Anaconda3", "miniforge3", "mambaforge"):
            p = os.path.join(b, r, "envs", env, "python.exe" if WIN else "bin/python")
            if os.path.exists(p):
                return p
    return ""


AUTO, NONE = "(otomatis)", "(tanpa)"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Drone Control")
        self.geometry("600x860")
        self.cfg_path = settings_path()
        cfg = load_settings(self.cfg_path)
        self.v = {k: (tk.BooleanVar(value=val) if isinstance(val, bool) else tk.StringVar(value=val))
                  for k, val in cfg.items()}
        self.proc = None
        self.tb = None
        self.q = queue.Queue()
        self.found_expert, self.found_student = {}, {}
        self.exp_map, self.stu_map = {}, {}
        self.exp_custom = self.stu_custom = ""
        self.v_exp, self.v_stu = tk.StringVar(), tk.StringVar()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(150, self._pump)
        self.after(300, self._startup)

    # ---------------------------------------------------------------- UI
    def _row(self, parent, label, key, browse=None, width=30):
        f = ttk.Frame(parent)
        f.pack(fill="x", pady=1)
        ttk.Label(f, text=label, width=20).pack(side="left")
        ttk.Entry(f, textvariable=self.v[key], width=width).pack(side="left", fill="x", expand=True)
        if browse:
            ttk.Button(f, text="...", width=3, command=lambda: self._browse(key, browse)).pack(side="left", padx=2)
        return f

    def _browse(self, key, kind):
        cur = self.v[key].get()
        if kind == "dir":
            p = filedialog.askdirectory(initialdir=cur or BASE)
        else:
            p = filedialog.askopenfilename(initialdir=os.path.dirname(cur) if cur else BASE,
                                           filetypes=[(kind, "*." + kind), ("Semua", "*.*")] if kind != "file" else None)
        if p:
            self.v[key].set(p)

    def _btn(self, parent, text, cmd):
        b = ttk.Button(parent, text=text, command=cmd)
        b.pack(fill="x", pady=2)
        return b

    def _model_row(self, parent, label, var, on_select, on_custom):
        f = ttk.Frame(parent)
        f.pack(fill="x", pady=1)
        ttk.Label(f, text=label, width=20).pack(side="left")
        cb = ttk.Combobox(f, textvariable=var, state="readonly")
        cb.pack(side="left", fill="x", expand=True)
        cb.bind("<<ComboboxSelected>>", lambda e: on_select())
        ttk.Button(f, text="File lain...", width=10, command=on_custom).pack(side="left", padx=2)
        return cb

    def _build_ui(self):
        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        self.status = ttk.Label(top, text="Tidak ada proses", relief="sunken", anchor="w")
        self.status.pack(side="left", fill="x", expand=True)
        ttk.Button(top, text="STOP", command=self.stop).pack(side="left", padx=4)

        # Track / Seed selalu terlihat
        sel = ttk.Frame(self, padding=(6, 0))
        sel.pack(fill="x")
        for lab, key in (("Track", "track"), ("Seed", "seed")):
            ttk.Label(sel, text=lab).pack(side="left")
            ttk.Combobox(sel, textvariable=self.v[key], values=("1", "2", "3"), width=4, state="readonly").pack(side="left", padx=(4, 14))
        for lab, key in (("Episode", "episodes"), ("Laps", "laps"), ("Time scale", "time_scale")):
            ttk.Label(sel, text=lab).pack(side="left")
            ttk.Entry(sel, textvariable=self.v[key], width=5).pack(side="left", padx=(4, 10))

        nb = ttk.Notebook(self)
        nb.pack(fill="x", padx=6, pady=4)
        self.nb = nb
        tabs = {n: ttk.Frame(nb, padding=6) for n in ("Pengaturan", "Model", "Expert", "Student", "Latih PPO", "Hasil")}
        for n, f in tabs.items():
            nb.add(f, text=n)

        # Pengaturan
        t = tabs["Pengaturan"]
        self._row(t, "Folder proyek Unity", "root", "dir")
        bar = ttk.Frame(t)
        bar.pack(fill="x", pady=3)
        ttk.Button(bar, text="Pindai ulang (isi otomatis)", command=lambda: self.autodetect(True)).pack(side="left")
        ttk.Button(bar, text="Muat config...", command=self.load_cfg_file).pack(side="left", padx=4)
        ttk.Button(bar, text="Simpan config ke...", command=self.save_cfg_file).pack(side="left")
        ttk.Button(bar, text="Buka folder config", command=self.open_cfg_dir).pack(side="left", padx=4)
        ttk.Label(t, text="Config aktif: " + self.cfg_path, foreground="#666").pack(anchor="w")
        ttk.Separator(t).pack(fill="x", pady=4)
        f = self._row(t, "python.exe (env)", "python", "exe")
        ttk.Button(f, text="Cari", width=5, command=self._auto_python).pack(side="left")
        self._row(t, "Conda env", "conda_env")
        f = self._row(t, "python.exe khusus PPO (opsional)", "python_ppo", "exe")
        ttk.Label(t, text="Kosongkan = pakai python.exe di atas. Isi bila PPO memakai env CPU terpisah.",
                  foreground="#666").pack(anchor="w")
        self._row(t, "Folder tools", "tools", "dir")
        self._row(t, "Folder config", "config", "dir")
        self._row(t, "Build .exe", "build", "exe")
        self._row(t, "Folder CSV Unity", "csv_dir", "dir")
        ttk.Label(t, text="Build kosong = mode Editor: tekan Play di Unity saat log menulis 'Menunggu Unity'.",
                  foreground="#666").pack(anchor="w", pady=(2, 0))

        # Model (ringkasan 3 lintasan x 3 seed)
        t = tabs["Model"]
        ttk.Label(t, text="Model terdeteksi (klik dua kali baris untuk memilih track/seed):").pack(anchor="w")
        cols = ("track", "seed", "expert", "student")
        self.tree = ttk.Treeview(t, columns=cols, show="headings", height=9)
        for c, w, h in (("track", 50, "Track"), ("seed", 45, "Seed"), ("expert", 230, "Expert (ONNX)"), ("student", 230, "Student (.pt)")):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w")
        self.tree.pack(fill="x", pady=4)
        self.tree.bind("<Double-1>", self._tree_pick)
        self.lbl_scan = ttk.Label(t, foreground="#666", justify="left")
        self.lbl_scan.pack(anchor="w")

        # Expert
        t = tabs["Expert"]
        self.cb_exp = self._model_row(t, "Model expert (.onnx)", self.v_exp, self._exp_selected, self._exp_other)
        self.lbl_onnx = ttk.Label(t, foreground="#666")
        self.lbl_onnx.pack(anchor="w")
        self._btn(t, "Evaluasi Expert", self.eval_expert)
        ttk.Separator(t).pack(fill="x", pady=6)
        self._row(t, "Episode data", "collect_eps")
        self._row(t, "Folder keluaran", "collect_out")
        self._row(t, "Noise aksi", "collect_noise")
        self._btn(t, "Kumpulkan data expert", self.collect)

        # Student
        t = tabs["Student"]
        self.cb_stu = self._model_row(t, "Model student (.pt)", self.v_stu, self._stu_selected, self._stu_other)
        self.lbl_ckpt = ttk.Label(t, foreground="#666")
        self.lbl_ckpt.pack(anchor="w")
        self._btn(t, "Evaluasi Student", self.eval_student)
        ttk.Separator(t).pack(fill="x", pady=6)
        self._row(t, "Iterasi DAgger", "dagger_iters")
        f = ttk.Frame(t)
        f.pack(fill="x", pady=1)
        ttk.Label(f, text="Device DAgger", width=20).pack(side="left")
        ttk.Combobox(f, textvariable=self.v["dagger_device"], values=["Auto", "GPU", "CPU"], state="readonly", width=10).pack(side="left")
        self._btn(t, "Latih Student (DAgger)", self.train_student)

        # Latih PPO
        t = tabs["Latih PPO"]
        f = ttk.Frame(t)
        f.pack(fill="x", pady=1)
        ttk.Label(f, text="YAML", width=20).pack(side="left")
        self.cb_yaml = ttk.Combobox(f, textvariable=self.v["yaml"], width=28)
        self.cb_yaml.pack(side="left", fill="x", expand=True)
        self._row(t, "Nama hasil (kosong=auto)", "run_id")
        f = ttk.Frame(t)
        f.pack(fill="x", pady=1)
        ttk.Label(f, text="Initialize from", width=20).pack(side="left")
        self.cb_init = ttk.Combobox(f, textvariable=self.v["init_from"], postcommand=self._refresh_init)
        self.cb_init.pack(side="left", fill="x", expand=True)
        self.lbl_run = ttk.Label(t, foreground="#666", justify="left")
        self.lbl_run.pack(anchor="w")
        f = ttk.Frame(t)
        f.pack(fill="x", pady=1)
        ttk.Label(f, text="Device PPO", width=20).pack(side="left")
        ttk.Combobox(f, textvariable=self.v["ppo_device"], values=["CPU", "GPU"], state="readonly", width=10).pack(side="left")
        ttk.Label(f, text="CPU = sembunyikan GPU (CUDA_VISIBLE_DEVICES=-1)", foreground="#666").pack(side="left", padx=6)
        f = ttk.Frame(t)
        f.pack(fill="x", pady=1)
        ttk.Checkbutton(f, text="Tampilkan grafik (tanpa --no-graphics)", variable=self.v["ppo_gfx"]).pack(side="left")
        ttk.Label(f, text="Time scale").pack(side="left", padx=(10, 2))
        ttk.Entry(f, textvariable=self.v["ppo_gfx_scale"], width=5).pack(side="left")
        ttk.Label(f, text="(lebih lambat; pakai Nama hasil terpisah)", foreground="#666").pack(side="left", padx=6)
        ttk.Checkbutton(t, text="--resume", variable=self.v["resume"]).pack(anchor="w")
        ttk.Checkbutton(t, text="--force (timpa hasil lama)", variable=self.v["force"]).pack(anchor="w")
        self._btn(t, "Mulai Latih PPO", self.train_ppo)
        self.btn_tb = self._btn(t, "Jalankan TensorBoard", self.toggle_tb)
        self._btn(t, "Buka TensorBoard di browser", lambda: webbrowser.open("http://localhost:6006"))

        # Hasil
        t = tabs["Hasil"]
        self._btn(t, "Buka folder CSV Unity", self.open_csv)
        self._btn(t, "Hapus CSV lama (track/seed ini)", self.delete_csv)
        self._btn(t, "Salin CSV (track/seed ini) ke tools/hasil_eval", self.copy_csv)
        self._row(t, "Target ringkasan", "summary_target")
        self._btn(t, "Ringkas evaluasi (summarize_eval.py)", self.summarize)

        # Log
        lf = ttk.Frame(self, padding=6)
        lf.pack(fill="both", expand=True)
        bar = ttk.Frame(lf)
        bar.pack(fill="x")
        ttk.Label(bar, text="Log").pack(side="left")
        ttk.Button(bar, text="Bersihkan", command=lambda: self.txt.delete("1.0", "end")).pack(side="right")
        self.txt = tk.Text(lf, height=12, wrap="word", bg="#111", fg="#ddd", insertbackground="#ddd")
        sc = ttk.Scrollbar(lf, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sc.set)
        sc.pack(side="right", fill="y")
        self.txt.pack(fill="both", expand=True)

        for k in ("track", "seed"):
            self.v[k].trace_add("write", lambda *_: self._on_ts())
        for k in ("tools", "config"):
            self.v[k].trace_add("write", lambda *_: self._refresh_yaml())
        if not self.g("init_from"):
            self.v["init_from"].set(AUTO)
        for k in ("track", "seed", "yaml", "run_id", "init_from", "resume", "tools", "config"):
            self.v[k].trace_add("write", lambda *_: self._refresh_run())
        self._refresh_choices()
        self._refresh_init()
        self._refresh_run()

    # ---------------------------------------------------------------- jalur
    def g(self, k):
        return self.v[k].get().strip()

    def config_dir(self):
        return self.g("config") or os.path.join(os.path.dirname(self.g("tools")), "config")

    def _ts(self):
        try:
            return int(self.g("track")), int(self.g("seed"))
        except ValueError:
            return 0, 0

    def expert_path(self):
        lab = self.v_exp.get()
        if lab.startswith("Kustom:") and self.exp_custom:
            return self.exp_custom
        return self.exp_map.get(lab, "")

    def student_path(self):
        lab = self.v_stu.get()
        if lab.startswith("Kustom:") and self.stu_custom:
            return self.stu_custom
        return self.stu_map.get(lab, "")

    def _fill_choices(self, found, var, cb, mapping):
        mapping.clear()
        labels = []
        for i, e in enumerate(found.get(self._ts(), [])):
            lab = e["label"] + ("   (otomatis)" if i == 0 else "")
            mapping[lab] = e["path"]
            labels.append(lab)
        cb["values"] = labels
        var.set(labels[0] if labels else "(tidak ditemukan - tekan Pindai ulang)")

    def _refresh_choices(self):
        self._fill_choices(self.found_expert, self.v_exp, self.cb_exp, self.exp_map)
        self._fill_choices(self.found_student, self.v_stu, self.cb_stu, self.stu_map)
        self._refresh_labels()

    def _refresh_labels(self):
        self.lbl_onnx.config(text=self.expert_path() or "-")
        self.lbl_ckpt.config(text=self.student_path() or "-")

    def _on_ts(self):
        self.exp_custom = self.stu_custom = ""
        self._refresh_choices()

    def _exp_selected(self):
        self.exp_custom = ""
        self._refresh_labels()

    def _stu_selected(self):
        self.stu_custom = ""
        self._refresh_labels()

    def _exp_other(self):
        p = filedialog.askopenfilename(initialdir=self.g("root") or BASE, filetypes=[("ONNX", "*.onnx"), ("Semua", "*.*")])
        if p:
            self.exp_custom = p
            self.v_exp.set("Kustom: " + os.path.basename(p))
            self._refresh_labels()

    def _stu_other(self):
        p = filedialog.askopenfilename(initialdir=self.g("root") or BASE, filetypes=[("PyTorch", "*.pt"), ("Semua", "*.*")])
        if p:
            self.stu_custom = p
            self.v_stu.set("Kustom: " + os.path.basename(p))
            self._refresh_labels()

    def _refresh_yaml(self):
        try:
            self.cb_yaml["values"] = [os.path.basename(p) for p in glob.glob(os.path.join(self.config_dir(), "*.yaml"))]
        except Exception:
            pass

    # ---------------------------------------------------------------- nama run PPO
    def results_dir(self):
        return os.path.join(self.config_dir(), "results")

    def run_name(self):
        """Nama folder hasil. Nama bebas diberi awalan trackT_seedS_ supaya terdeteksi di tab Expert."""
        base = f"track{self.g('track')}_seed{self.g('seed')}"
        name = re.sub(r'[\\/:*?"<>|\s]+', "_", self.g("run_id")).strip("._")
        if not name:
            yaml = os.path.splitext(self.g("yaml"))[0].lower()
            return base + ("_ft" if yaml.endswith("_ft") else "")
        if RUN_RE.match(name) or os.path.isdir(os.path.join(self.results_dir(), name)):
            return name
        return f"{base}_{name}"

    def init_source(self):
        """Run sumber untuk --initialize-from ('' = tidak dipakai)."""
        val = self.g("init_from")
        if self.v["resume"].get() or val == NONE:
            return ""
        if val and val != AUTO:
            return val
        if os.path.splitext(self.g("yaml"))[0].lower().endswith("_ft"):
            return f"track{self.g('track')}_seed{self.g('seed')}"
        return ""

    def _refresh_init(self):
        runs = glob.glob(os.path.join(self.results_dir(), "*", "DroneState", "checkpoint.pt"))
        names = sorted(os.path.basename(os.path.dirname(os.path.dirname(p))) for p in runs)
        self.cb_init["values"] = [AUTO, NONE] + names

    def _refresh_run(self):
        src = self.init_source()
        if self.v["resume"].get():
            note = "tidak dipakai (--resume melanjutkan run ini sendiri)"
        else:
            note = src or "tidak ada (latih dari nol)"
        self.lbl_run.config(text=f"Disimpan ke: results/{self.run_name()}\nInisialisasi: {note}")

    def _auto_python(self):
        p = find_python(self.g("conda_env"))
        if p:
            self.v["python"].set(p)
        else:
            messagebox.showinfo("Drone Control", "python.exe env tidak ketemu.\nDi Anaconda Prompt (env aktif) jalankan:  where python\nlalu tempel hasilnya.")

    # ---------------------------------------------------------------- pindai otomatis
    def _startup(self):
        root = self.g("root")
        if not root or not os.path.isdir(root):
            root = guess_root(self.g("tools")) or guess_root(BASE) or guess_root(os.getcwd())
            if root:
                self.v["root"].set(root)
        if not self.g("root") or not os.path.isdir(self.g("root")):
            messagebox.showinfo("Drone Control", "Pilih folder proyek Unity Anda (yang berisi folder Assets).\n"
                                "Panel akan mencari tools, config, build, CSV, dan semua model sendiri.")
            p = filedialog.askdirectory(title="Folder proyek Unity")
            if p:
                self.v["root"].set(p)
        if self.g("root"):
            self.autodetect(False)
        else:
            self._refresh_choices()

    def autodetect(self, overwrite):
        """overwrite=False: hanya isi kolom yang kosong / path-nya sudah tidak ada. True: pakai hasil pindai."""
        root = self.g("root")
        if not root or not os.path.isdir(root):
            messagebox.showerror("Drone Control", "Isi 'Folder proyek Unity' dulu (folder yang berisi Assets).")
            return
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            res = scan_project(root)
        finally:
            self.config(cursor="")

        def setp(key, val):
            if not val:
                return
            cur = self.g(key)
            if overwrite or not cur or not os.path.exists(cur):
                self.v[key].set(val)

        if res["tools"]:
            tools = sorted(res["tools"], key=len)[0]
            setp("tools", tools)
            cfg = os.path.join(os.path.dirname(tools), "config")
            if os.path.isdir(cfg):
                setp("config", cfg)
        if res["exes"]:
            setp("build", sorted(res["exes"], key=os.path.getmtime, reverse=True)[0])
        setp("csv_dir", detect_csv_dir(self.g("build")))
        if not self.g("python") or not os.path.exists(self.g("python")):
            self.v["python"].set(find_python(self.g("conda_env")) or self.g("python"))

        self.found_expert = classify_expert(res["onnx"], root)
        self.found_student = classify_student(res["pt"], root)
        self._refresh_choices()
        self._refresh_yaml()
        self._refresh_tree()
        self._save()
        self._log(f"[pindai] tools={len(res['tools'])} | build={len(res['exes'])} | "
                  f"expert={sum(len(v) for v in self.found_expert.values())} | "
                  f"student={sum(len(v) for v in self.found_student.values())}\n")

    def _refresh_tree(self):
        self.tree.delete(*self.tree.get_children())
        n_e = n_s = 0
        for t in (1, 2, 3):
            for s in (1, 2, 3):
                e = self.found_expert.get((t, s))
                st = self.found_student.get((t, s))
                if e:
                    n_e += 1
                if st:
                    n_s += 1
                e_txt = ("OK  " + os.path.basename(os.path.dirname(e[0]["path"]))) if e else "-  belum ada"
                if st:
                    ck = os.path.basename(os.path.dirname(st[0]["path"]))
                    s_txt = ("OK  " if ck.lower() == "student_final" else "!   ") + ck + ("" if ck.lower() == "student_final" else " (belum final)")
                else:
                    s_txt = "-  belum ada"
                self.tree.insert("", "end", values=(t, s, e_txt, s_txt))
        self.lbl_scan.config(text=f"Expert: {n_e}/9 model   |   Student: {n_s}/9 model\n"
                                  "OK = siap dipakai   ! = hanya checkpoint iterasi   - = tidak ditemukan")

    def _tree_pick(self, _event):
        sel = self.tree.selection()
        if sel:
            t, s = self.tree.item(sel[0], "values")[:2]
            self.v["track"].set(str(t))
            self.v["seed"].set(str(s))

    # ---------------------------------------------------------------- config file
    def _data(self):
        return {k: v.get() for k, v in self.v.items()}

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.cfg_path), exist_ok=True)
            with open(self.cfg_path, "w", encoding="utf-8") as f:
                json.dump(self._data(), f, indent=1, ensure_ascii=False)
        except Exception:
            pass

    def save_cfg_file(self):
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")], initialfile="drone_control_config.json")
        if p:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(self._data(), f, indent=1, ensure_ascii=False)
            self._log(f"[config] disimpan ke {p}\n")

    def load_cfg_file(self):
        p = filedialog.askopenfilename(filetypes=[("JSON", "*.json"), ("Semua", "*.*")])
        if not p:
            return
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            messagebox.showerror("Drone Control", f"Gagal membaca config:\n{e}")
            return
        for k, val in data.items():
            if k in self.v:
                self.v[k].set(val)
        self._save()
        self.autodetect(False)
        self._log(f"[config] dimuat dari {p}\n")

    def open_cfg_dir(self):
        d = os.path.dirname(self.cfg_path)
        (os.startfile if WIN else webbrowser.open)(d)

    # ---------------------------------------------------------------- proses
    def _py(self):
        if self.g("python"):
            return [self.g("python")]
        return ["conda", "run", "--no-capture-output", "-n", self.g("conda_env"), "python"]

    def _need(self, path, what):
        if not path:
            messagebox.showerror("Drone Control", f"{what} tidak ditemukan untuk track {self.g('track')} seed {self.g('seed')}.\n"
                                 "Tekan 'Pindai ulang' di tab Pengaturan, atau pilih lewat 'File lain...'.")
            return False
        if not os.path.exists(path):
            messagebox.showerror("Drone Control", f"{what} tidak ditemukan:\n{path}")
            return False
        return True

    def run(self, label, cmd, cwd, editor_hint=False, extra_env=None):
        if self.proc and self.proc.poll() is None:
            messagebox.showwarning("Drone Control", "Masih ada proses berjalan. Tekan STOP dulu.")
            return
        if not os.path.isdir(cwd):
            messagebox.showerror("Drone Control", f"Folder kerja tidak ada:\n{cwd}")
            return
        self._save()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        if extra_env:
            env.update(extra_env)
            self._log("[env] " + ", ".join(f"{k}={v}" for k, v in extra_env.items()) + "\n")
        self._log("$ " + subprocess.list2cmdline(cmd) + "\n\n")
        if editor_hint:
            self._log("[Mode Editor] Tekan Play di Unity setelah muncul 'Menunggu Unity'.\n\n")
        try:
            self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         creationflags=NOWIN, shell=(WIN and cmd[0] == "conda"))
        except Exception as e:
            messagebox.showerror("Drone Control", f"Gagal menjalankan:\n{e}")
            return
        self.label, self.t0 = label, time.time()
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, p):
        import codecs
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            chunk = p.stdout.read1(4096)
            if not chunk:
                break
            t = dec.decode(chunk).replace("\r\n", "\n").replace("\r", "\n")
            self.q.put(t)
        p.wait()
        self.q.put(f"\n[selesai, kode {p.returncode}]\n")

    def _pump(self):
        try:
            while True:
                self._log(self.q.get_nowait())
        except queue.Empty:
            pass
        if self.proc and self.proc.poll() is None:
            self.status.config(text=f"BERJALAN: {self.label}  ({int(time.time() - self.t0)} dtk)")
        else:
            self.status.config(text="Tidak ada proses")
        self.after(300, self._pump)

    def _log(self, s):
        self.txt.insert("end", s)
        self.txt.see("end")

    @staticmethod
    def _kill(p):
        if p and p.poll() is None:
            if WIN:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], creationflags=NOWIN)
            else:
                p.terminate()

    def stop(self):
        self._kill(self.proc)

    def _close(self):
        self._save()
        self._kill(self.proc)
        self._kill(self.tb)
        self.destroy()

    # ---------------------------------------------------------------- aksi
    def _common(self):
        a = ["--track", self.g("track"), "--seed", self.g("seed")]
        return a

    def _env(self):
        return ["--env", self.g("build")] if self.g("build") else []

    def eval_expert(self):
        onnx = self.expert_path()
        if not self._need(onnx, "ONNX expert"):
            return
        a = ["--onnx", onnx, *self._common(), "--episodes", self.g("episodes"), "--laps", self.g("laps"),
             "--time_scale", self.g("time_scale"), *self._env()]
        self.run("Eval Expert", self._py() + [os.path.join(self.g("tools"), "eval_ppo.py")] + a,
                 self.g("tools"), not self.g("build"))

    def eval_student(self):
        ck = self.student_path()
        if not self._need(ck, "Checkpoint student"):
            return
        if "student_iter" in ck.replace("\\", "/"):
            if not messagebox.askyesno("Checkpoint iterasi", "Ini checkpoint iterasi, bukan student_final:\n" + ck + "\n\nLanjut evaluasi?"):
                return
        a = ["--ckpt", ck, *self._common(), "--episodes", self.g("episodes"), "--laps", self.g("laps"),
             "--time_scale", self.g("time_scale"), *self._env()]
        self.run("Eval Student", self._py() + [os.path.join(self.g("tools"), "eval_student.py")] + a,
                 self.g("tools"), not self.g("build"))

    def collect(self):
        onnx = self.expert_path()
        if not self._need(onnx, "ONNX expert"):
            return
        a = ["--onnx", onnx, *self._common(), "--episodes", self.g("collect_eps"), "--out", self.g("collect_out"),
             "--noise", self.g("collect_noise"), *self._env()]
        self.run("Kumpulkan data expert", self._py() + [os.path.join(self.g("tools"), "collect_expert_data.py")] + a,
                 self.g("tools"), not self.g("build"))

    def train_student(self):
        if not self._confirm_train("Latih Student"):
            return
        onnx = self.expert_path()
        if not self._need(onnx, "ONNX expert"):
            return
        work = os.path.join("dagger", f"track{self.g('track')}_seed{self.g('seed')}")
        a = ["--onnx", onnx, "--work", work, *self._common(), "--iters", self.g("dagger_iters"), "--device",
             {"GPU": "cuda", "CPU": "cpu"}.get(self.g("dagger_device"), "auto"), *self._env()]
        self.run("Latih Student (DAgger)", self._py() + [os.path.join(self.g("tools"), "dagger_train.py")] + a,
                 self.g("tools"), not self.g("build"))

    def _confirm_train(self, what):
        return messagebox.askyesno(
            "Pelatihan",
            what + " berhari-hari dan akan berhenti bila panel ditutup.\n"
            "Disarankan lewat terminal (run_track.ps1 / train_all.ps1).\n\nLanjutkan dari panel?")

    def _learn_prefix(self):
        py = self.g("python_ppo") or self.g("python")
        if py:
            return [py, "-m", "mlagents.trainers.learn"]
        return ["conda", "run", "--no-capture-output", "-n", self.g("conda_env"), "mlagents-learn"]

    def train_ppo(self):
        if not self._confirm_train("Latih PPO"):
            return
        yaml = os.path.join(self.config_dir(), self.g("yaml"))
        if not self._need(yaml, "YAML"):
            return
        t, s = self.g("track"), self.g("seed")
        rid, src = self.run_name(), self.init_source()
        exists = os.path.isdir(os.path.join(self.results_dir(), rid))
        resume, force = self.v["resume"].get(), self.v["force"].get()
        problem = ""
        saved = os.path.exists(os.path.join(self.results_dir(), rid, "DroneState", "checkpoint.pt"))
        if resume and not saved:
            problem = f"--resume dicentang, tetapi results/{rid} belum punya checkpoint. Hapus centang --resume."
        elif exists and not resume and not force:
            problem = f"results/{rid} sudah ada. Ganti Nama hasil (atau centang --resume untuk melanjutkan)."
        elif src == rid:
            problem = f"Nama hasil sama dengan sumber Initialize from ({src}). Ganti Nama hasil."
        elif src and not os.path.exists(os.path.join(self.results_dir(), src, "DroneState", "checkpoint.pt")):
            problem = f"Sumber Initialize from tidak punya checkpoint:\nresults/{src}"
        if problem:
            messagebox.showerror("Drone Control", problem)
            return
        a = [yaml, f"--run-id={rid}", f"--seed={s}"]
        if src:
            a.append(f"--initialize-from={src}")
        if self.v["resume"].get():
            a.append("--resume")
        if self.v["force"].get():
            a.append("--force")
        if self.g("build"):
            if self.v["ppo_gfx"].get():
                a += [f"--env={self.g('build')}", f"--time-scale={self.g('ppo_gfx_scale') or '2'}",
                      "--width=1280", "--height=720"]
            else:
                a += [f"--env={self.g('build')}", "--no-graphics", f"--time-scale={self.g('time_scale')}"]
            a += ["--env-args", "-track", t, "-seed", s, "-csv", f"train_{rid}.csv", "-run", rid]
        self.run(f"Latih PPO: {rid}", self._learn_prefix() + a, self.config_dir(), not self.g("build"),
                 extra_env={"CUDA_VISIBLE_DEVICES": "-1"} if self.g("ppo_device") == "CPU" else None)

    def toggle_tb(self):
        if self.tb and self.tb.poll() is None:
            self._kill(self.tb)
            self.btn_tb.config(text="Jalankan TensorBoard")
            return
        logdir = os.path.join(self.config_dir(), "results")
        if self.g("python"):
            cmd = [self.g("python"), "-m", "tensorboard.main", "--logdir", logdir, "--port", "6006"]
        else:
            cmd = ["conda", "run", "--no-capture-output", "-n", self.g("conda_env"), "tensorboard", "--logdir", logdir, "--port", "6006"]
        try:
            self.tb = subprocess.Popen(cmd, cwd=self.config_dir(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       creationflags=NOWIN, shell=(WIN and cmd[0] == "conda"))
            self.btn_tb.config(text="Stop TensorBoard")
            self._log("TensorBoard dijalankan di http://localhost:6006\n")
        except Exception as e:
            messagebox.showerror("Drone Control", str(e))

    def summarize(self):
        # Jalankan DI DALAM folder target supaya per_seed.csv / ringkasan_antar_seed.csv tidak menimpa berkas di tools\
        tgt = self.g("summary_target")
        if not os.path.isabs(tgt):
            tgt = os.path.join(self.g("tools"), tgt)
        if not os.path.isdir(tgt):
            messagebox.showerror("Drone Control", f"Folder target tidak ada:\n{tgt}")
            return
        self.run("Ringkas evaluasi", self._py() + [os.path.join(self.g("tools"), "summarize_eval.py"), "."], tgt)

    # ---------------------------------------------------------------- CSV
    def _csv_dir(self):
        d = self.g("csv_dir")
        if d and os.path.isdir(d):
            return d
        messagebox.showinfo("Drone Control", "Isi 'Folder CSV Unity' di tab Pengaturan.\n"
                            "Biasanya: C:\\Users\\<nama>\\AppData\\LocalLow\\<Company>\\<Product>")
        return None

    def _csv_files(self):
        d = self._csv_dir()
        if not d:
            return []
        return glob.glob(os.path.join(d, f"episode_metrics_track{self.g('track')}_seed{self.g('seed')}*.csv"))

    def open_csv(self):
        d = self._csv_dir()
        if d:
            (os.startfile if WIN else webbrowser.open)(d)

    def _latency_files(self):
        pat = f"episode_metrics_track{self.g('track')}_seed{self.g('seed')}*_latency.csv"
        return glob.glob(os.path.join(self.g("tools"), pat))

    def delete_csv(self):
        fs = self._csv_files() + self._latency_files()
        if not fs:
            return
        if messagebox.askyesno("Hapus CSV lama?", "\n".join(os.path.basename(f) for f in fs)):
            for f in fs:
                os.remove(f)

    def copy_csv(self):
        n = 0
        for f in self._csv_files():
            name = os.path.basename(f)
            if name.endswith("_latency.csv"):
                continue
            dst = os.path.join(self.g("tools"), "hasil_eval", "vision" if "_vision" in name else "ppo")
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(f, os.path.join(dst, name))
            n += 1
        for f in self._latency_files():
            name = os.path.basename(f)
            dst = os.path.join(self.g("tools"), "hasil_eval", "vision" if "_vision" in name else "ppo")
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(f, os.path.join(dst, name))
            n += 1
        messagebox.showinfo("Drone Control", f"{n} file CSV (termasuk latensi) disalin ke tools/hasil_eval/{{ppo|vision}}.")


if __name__ == "__main__":
    App().mainloop()

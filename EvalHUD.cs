// EvalHUD.cs -- HUD evaluasi/demo: kecepatan, putaran berhasil dan gagal, waktu putaran, dan minimap posisi drone di lintasan.
//
// PEMASANGAN: otomatis. Saat game start (Editor maupun build .exe), HUD membuat dirinya sendiri bila belum ada di scene,
// jadi tidak perlu menambahkan komponen secara manual. Nonaktifkan dengan argumen build: -nohud  (mis. untuk training).
// Tidak dibuat bila berjalan -batchmode / -nographics. Menu Tools > Drone > Tambah Eval HUD ke scene tetap ada bila ingin mengatur
// parameternya di Inspector. DroneAgent dan TrackManager dicari otomatis. Hanya membaca data, tidak mengubah fisika maupun reward.
//
// Menampilkan:
//   - kecepatan saat ini (m/s dan km/j) + bar, kecepatan tertinggi
//   - gerbang ke-k dari N, nomor putaran, waktu putaran (sekarang / terakhir / tercepat)
//   - jumlah putaran berhasil, gagal, tingkat keberhasilan, penyebab gagal terakhir
//   - minimap gaya game balap (utara = +Z di atas): bentuk jalan asli (kurva yang sama dengan TrackVisualizer, digambar ke tekstur
//     sekali tiap lintasan berganti), titik gerbang (putih = belum, hijau = lewat, oranye = target), garis Start,
//     dan drone sebagai ikon panah yang menghadap arah terbangnya
// Tombol di layar: Reset statistik, Peta on/off. Pintasan keyboard (bila Input Manager lama aktif): H = HUD, M = peta.
// Statistik di-reset otomatis saat lintasan diganti (tombol Track 1/2/3).
//
// Definisi hitungan (mengikuti DroneAgent v16):
//   berhasil = satu putaran penuh melewati semua gerbang (lap_complete);
//   gagal    = percobaan yang berakhir karena tabrakan, stall, gerbang terlewat/dilompati, atau keluar arena.
//   Dengan evalLaps = 0 (tak terbatas), drone terus terbang sampai gagal: mis. 3 putaran lalu menabrak = 3 berhasil, 1 gagal.
//   Dengan evalLaps = 1, tiap episode = satu percobaan.

using System.Collections.Generic;
using UnityEngine;

public class EvalHUD : MonoBehaviour
{
    public enum Corner { TopLeft, TopRight, BottomLeft, BottomRight }

    [Header("Referensi (kosong = dicari otomatis)")]
    public DroneAgent agent;
    public TrackManager track;

    [Header("Tampilan")]
    public bool showHUD = true;
    public bool showMinimap = true;
    public Corner hudCorner = Corner.TopLeft;
    public Corner mapCorner = Corner.TopRight;     // jangan sama dengan hudCorner
    public float hudWidth = 270f;                  // piksel pada tinggi layar acuan
    public float mapSize = 240f;                   // sisi minimap (persegi), piksel pada tinggi layar acuan
    public float margin = 12f;
    public float referenceHeight = 720f;           // ukuran UI ikut membesar bila layar lebih tinggi dari ini
    [Tooltip("Batas atas bar kecepatan (m/s). 0 = otomatis dari maxSpeed agen.")]
    public float speedBarMax = 0f;

    [Header("Minimap")]
    public bool showTrail = false;                 // jejak terbang (titik kecil); default mati supaya bersih seperti game balap
    public float trailMinStep = 1f;                // m, jarak minimum antar titik jejak
    public int trailMaxPoints = 300;
    [Range(0.02f, 0.3f)] public float mapPaddingFrac = 0.09f;   // ruang kosong di tepi peta (pecahan dari sisi)
    public int mapTexSize = 320;                   // resolusi tekstur jalan
    public float mapRoadWidth = 0f;                // lebar jalan di peta (m dunia). 0 = ikut TrackVisualizer.roadWidth
    public Color mapRoadColor = new Color(0.82f, 0.85f, 0.90f, 1f);
    public Color mapOutlineColor = new Color(0.04f, 0.05f, 0.07f, 0.95f);

    // ------------------------------------------------------------------
    float topSpeed;
    string lastTrackName;
    int lastEpisode = -1;
    float findTimer;
    readonly List<Vector2> trail = new List<Vector2>();     // (x, z) dunia
    float hudH = 330f;

    // peta (tekstur jalan hasil bake)
    Texture2D mapTex;
    string mapSig;
    float mapCx, mapCz, mapScaleN;                 // dunia (x,z) -> normalisasi 0..1: n = 0.5 + (w - c) * scaleN
    const int ArrowCount = 24;

    static Texture2D white, circle;
    static Texture2D[] arrows;
    GUIStyle lbl, val, big, small, btn;
    bool guiReady;

    static readonly Color Bg = new Color(0f, 0f, 0f, 0.62f);
    static readonly Color Dim = new Color(0.75f, 0.78f, 0.82f);
    static readonly Color Good = new Color(0.40f, 0.92f, 0.45f);
    static readonly Color Bad = new Color(1f, 0.42f, 0.38f);
    static readonly Color Warn = new Color(1f, 0.78f, 0.25f);
    static readonly Color Cyan = new Color(0.35f, 0.85f, 1f);

    // ------------------------------------------------------------------
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void AutoCreate()
    {
        if (Application.isBatchMode) return;                         // tanpa layar: tidak perlu HUD
        foreach (string a in System.Environment.GetCommandLineArgs())
            if (a == "-nohud") return;
        if (FindFirstObjectByType<EvalHUD>() != null) return;        // sudah dipasang manual di scene
        new GameObject("EvalHUD").AddComponent<EvalHUD>();
    }

    float waitT;
    bool warned;

    void Start()
    {
        Debug.Log("[EvalHUD] aktif (H = sembunyikan HUD, M = peta; argumen -nohud menonaktifkan).");
    }

    void FindRefs()
    {
        if (agent == null) agent = FindFirstObjectByType<DroneAgent>();
        if (agent != null && track == null)
        {
            track = agent.track != null ? agent.track : agent.GetComponentInParent<TrackManager>();
            if (track == null) track = FindFirstObjectByType<TrackManager>();
        }
    }

    void ResetAll()
    {
        if (agent != null) agent.ResetEvalStats();
        topSpeed = 0f;
        trail.Clear();
    }

    void Update()
    {
        if (agent == null || track == null)
        {
            findTimer -= Time.unscaledDeltaTime;
            if (findTimer <= 0f) { findTimer = 0.5f; FindRefs(); }
            if (agent == null || track == null)
            {
                waitT += Time.unscaledDeltaTime;
                if (waitT > 5f && !warned) { warned = true; Debug.LogWarning("[EvalHUD] DroneAgent/TrackManager tidak ditemukan di scene ini, HUD tidak tampil."); }
                return;
            }
        }

#if ENABLE_LEGACY_INPUT_MANAGER
        if (Input.GetKeyDown(KeyCode.H)) showHUD = !showHUD;
        if (Input.GetKeyDown(KeyCode.M)) showMinimap = !showMinimap;
#endif

        // lintasan diganti -> statistik lama tidak relevan lagi
        string tn = track.trackName;
        if (tn != lastTrackName)
        {
            if (lastTrackName != null) ResetAll();
            lastTrackName = tn;
        }

        float spd = agent.SpeedMS;
        if (spd > topSpeed) topSpeed = spd;

        if (showMinimap) EnsureMap();

        // jejak: dikosongkan tiap episode baru
        if (agent.EpisodeNumber != lastEpisode) { lastEpisode = agent.EpisodeNumber; trail.Clear(); }
        if (showTrail)
        {
            Vector3 p = agent.transform.position;
            Vector2 p2 = new Vector2(p.x, p.z);
            if (trail.Count == 0 || (trail[trail.Count - 1] - p2).sqrMagnitude >= trailMinStep * trailMinStep)
            {
                trail.Add(p2);
                if (trail.Count > trailMaxPoints) trail.RemoveAt(0);
            }
        }
    }

    // ------------------------------------------------------------------
    void InitGUI()
    {
        if (guiReady && white != null && circle != null) return;
        if (white == null)
        {
            white = new Texture2D(1, 1, TextureFormat.RGBA32, false);
            white.SetPixel(0, 0, Color.white);
            white.Apply();
        }
        if (circle == null) circle = MakeCircle(48);
        if (arrows == null) MakeArrows();

        lbl = new GUIStyle(GUI.skin.label); lbl.fontSize = 13; lbl.alignment = TextAnchor.MiddleLeft; lbl.richText = true; lbl.normal.textColor = Dim;
        val = new GUIStyle(lbl); val.alignment = TextAnchor.MiddleRight; val.fontStyle = FontStyle.Bold; val.normal.textColor = Color.white;
        big = new GUIStyle(lbl); big.fontSize = 28; big.fontStyle = FontStyle.Bold; big.normal.textColor = Color.white;
        small = new GUIStyle(lbl); small.fontSize = 11; small.normal.textColor = new Color(0.8f, 0.8f, 0.8f, 0.9f);
        btn = new GUIStyle(GUI.skin.button); btn.fontSize = 12;
        guiReady = true;
    }

    static Texture2D MakeCircle(int n)
    {
        var t = new Texture2D(n, n, TextureFormat.RGBA32, false);
        t.filterMode = FilterMode.Bilinear;
        float r = n * 0.5f;
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
            {
                float d = Vector2.Distance(new Vector2(x + 0.5f, y + 0.5f), new Vector2(r, r));
                t.SetPixel(x, y, new Color(1f, 1f, 1f, Mathf.Clamp01(r - d)));
            }
        t.Apply();
        return t;
    }

    void OnDestroy()
    {
        if (circle != null) Destroy(circle);
        if (white != null) Destroy(white);
        if (mapTex != null) Destroy(mapTex);
        if (arrows != null) { foreach (var a in arrows) if (a != null) Destroy(a); arrows = null; }
    }

    // ------------------------------------------------------------------
    void OnGUI()
    {
        if (!showHUD || agent == null || track == null) return;
        InitGUI();

        Matrix4x4 oldM = GUI.matrix;
        Color oldC = GUI.color;
        float ui = Mathf.Max(0.75f, Screen.height / Mathf.Max(100f, referenceHeight));
        GUI.matrix = Matrix4x4.Scale(new Vector3(ui, ui, 1f));
        float sw = Screen.width / ui, sh = Screen.height / ui;

        DrawHUD(Place(hudCorner, hudWidth, hudH, sw, sh));
        if (showMinimap && track.GateCount > 0)
            DrawMinimap(Place(mapCorner, mapSize, mapSize, sw, sh));

        GUI.matrix = oldM;
        GUI.color = oldC;
    }

    Rect Place(Corner c, float w, float h, float sw, float sh)
    {
        bool left = c == Corner.TopLeft || c == Corner.BottomLeft;
        bool top = c == Corner.TopLeft || c == Corner.TopRight;
        return new Rect(left ? margin : sw - w - margin, top ? margin : sh - h - margin, w, h);
    }

    void FillRect(Rect r, Color c)
    {
        GUI.color = c;
        GUI.DrawTexture(r, white);
        GUI.color = Color.white;
    }

    void Row(float x, float w, ref float y, string label, string value, Color c)
    {
        GUI.Label(new Rect(x, y, w, 20f), label, lbl);
        var old = val.normal.textColor;
        val.normal.textColor = c;
        GUI.Label(new Rect(x, y, w, 20f), value, val);
        val.normal.textColor = old;
        y += 20f;
    }

    static string Sec(float t) => t < 0f ? "-" : t.ToString("F2") + " s";

    static string ReasonText(string r)
    {
        switch (r)
        {
            case "lap_complete": return "Putaran selesai";
            case "collision_object": return "Menabrak gerbang/objek";
            case "collision_ground": return "Menabrak tanah";
            case "missed_gate": return "Gerbang terlewat";
            case "skip_gate": return "Gerbang dilompati";
            case "stall": return "Berhenti / macet";
            case "ceiling": return "Terlalu tinggi";
            case "radius": return "Keluar arena";
            case "timeout": return "Waktu habis";
            default: return r;
        }
    }

    // ------------------------------------------------------------------
    void DrawHUD(Rect r)
    {
        FillRect(r, Bg);
        GUI.BeginGroup(r);
        float x = 10f, w = r.width - 20f, y = 8f;

        GUI.Label(new Rect(x, y, w, 20f), "<b>EVALUASI</b>  <color=#9fd8ff>" + track.trackName + "</color>", lbl);
        y += 22f;

        // kecepatan
        float spd = agent.SpeedMS;
        GUI.Label(new Rect(x, y, w, 34f), spd.ToString("F1") + " <size=14>m/s</size>", big);
        GUI.Label(new Rect(x, y, w, 34f), (spd * 3.6f).ToString("F0") + " km/j", val);
        y += 36f;
        float barMax = speedBarMax > 0f ? speedBarMax : Mathf.Max(1f, agent.maxSpeed * 1.25f);
        float f = Mathf.Clamp01(spd / barMax);
        FillRect(new Rect(x, y, w, 8f), new Color(1f, 1f, 1f, 0.15f));
        FillRect(new Rect(x, y, w * f, 8f), Color.Lerp(Good, Bad, Mathf.Clamp01((f - 0.6f) / 0.4f)));
        y += 14f;
        Row(x, w, ref y, "Kecepatan tertinggi", topSpeed.ToString("F1") + " m/s", Color.white);

        y += 4f;
        int n = track.GateCount;
        Row(x, w, ref y, "Gerbang berikutnya", (Mathf.Min(track.NextIndex + 1, n)) + " / " + n, Color.white);
        Row(x, w, ref y, "Putaran ke-", agent.CurrentLapNumber.ToString(), Color.white);
        Row(x, w, ref y, "Waktu putaran ini", Sec(agent.CurrentLapTime), Color.white);
        Row(x, w, ref y, "Putaran terakhir", Sec(agent.LastLapTime), Color.white);
        Row(x, w, ref y, "Tercepat", Sec(agent.BestLapTime), Warn);

        y += 4f;
        FillRect(new Rect(x, y, w, 1f), new Color(1f, 1f, 1f, 0.25f));
        y += 5f;
        int ok = agent.LapsSuccess, bad = agent.LapsFailed, tot = ok + bad;
        Row(x, w, ref y, "Putaran berhasil", ok.ToString(), Good);
        Row(x, w, ref y, "Putaran gagal", bad.ToString(), Bad);
        Row(x, w, ref y, "Tingkat keberhasilan", tot > 0 ? (100f * ok / tot).ToString("F0") + " %" : "-", Color.white);
        Row(x, w, ref y, "Akhir terakhir", ReasonText(agent.LastEndReason), agent.LastEndReason == "lap_complete" ? Good : (agent.LastEndReason == "-" ? Color.white : Bad));

        y += 6f;
        float bw = (w - 6f) * 0.5f;
        if (GUI.Button(new Rect(x, y, bw, 24f), "Reset statistik", btn)) ResetAll();
        if (GUI.Button(new Rect(x + bw + 6f, y, bw, 24f), showMinimap ? "Peta: ON" : "Peta: OFF", btn)) showMinimap = !showMinimap;
        y += 32f;

        GUI.EndGroup();
        if (Event.current.type == EventType.Repaint) hudH = y;
    }

    // ------------------------------------------------------------------
    // Bake bentuk jalan ke tekstur
    // ------------------------------------------------------------------
    static Vector2 XZ(Vector3 v) { return new Vector2(v.x, v.z); }

    static Vector2 Hermite(Vector2 p0, Vector2 m0, Vector2 p1, Vector2 m1, float t)
    {
        float t2 = t * t, t3 = t2 * t;
        return p0 * (2f * t3 - 3f * t2 + 1f) + m0 * (t3 - 2f * t2 + t) + p1 * (-2f * t3 + 3f * t2) + m1 * (t3 - t2);
    }

    // tanda tangan lintasan: berubah bila gerbang diganti/dipindah (ganti Track, trackScale, dst.)
    string Signature()
    {
        float sum = 0f;
        for (int i = 0; i < track.GateCount; i++)
        {
            Transform g = track.gates[i];
            if (g == null) return null;                    // sedang dibangun ulang
            sum += g.position.x * (i + 1) + g.position.z * (i + 2);
        }
        if (track.startPoint != null) sum += track.startPoint.position.x * 7f + track.startPoint.position.z * 13f;
        return track.trackName + "|" + track.GateCount + "|" + sum.ToString("F2");
    }

    void EnsureMap()
    {
        if (track == null || track.GateCount < 2) return;
        string sig = Signature();
        if (sig == null || sig == mapSig) return;
        mapSig = sig;
        BakeMap();
    }

    static void Stamp(float[] a, int N, float cx, float cy, float rad)
    {
        int x0 = Mathf.Max(0, Mathf.FloorToInt(cx - rad - 1f)), x1 = Mathf.Min(N - 1, Mathf.CeilToInt(cx + rad + 1f));
        int y0 = Mathf.Max(0, Mathf.FloorToInt(cy - rad - 1f)), y1 = Mathf.Min(N - 1, Mathf.CeilToInt(cy + rad + 1f));
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++)
            {
                float dx = x + 0.5f - cx, dy = y + 0.5f - cy;
                float c = Mathf.Clamp01(rad + 0.5f - Mathf.Sqrt(dx * dx + dy * dy));
                int i = y * N + x;
                if (c > a[i]) a[i] = c;
            }
    }

    void BakeMap()
    {
        // 1. titik kontrol: Start + gerbang (sama seperti TrackVisualizer, loop tertutup)
        bool hasStart = track.startPoint != null;
        var P = new List<Vector2>();
        var T = new List<Vector2>();
        if (hasStart) { P.Add(XZ(track.startPoint.position)); T.Add(Vector2.zero); }
        for (int i = 0; i < track.GateCount; i++)
        {
            Transform g = track.gates[i];
            P.Add(XZ(g.position));
            Vector2 f = XZ(g.forward);
            T.Add(f.sqrMagnitude > 1e-6f ? f.normalized : Vector2.up);
        }
        int m = P.Count;
        if (m < 3) return;
        if (hasStart) T[0] = (P[1] - P[m - 1]).normalized;

        // 2. kurva Hermite melewati tiap titik, tegak lurus gerbang; sampel tiap ~0,5 m
        var dense = new List<Vector2>();
        for (int a = 0; a < m; a++)
        {
            int b = (a + 1) % m;
            float L = (P[b] - P[a]).magnitude;
            Vector2 m0 = T[a] * L, m1 = T[b] * L;
            int cnt = Mathf.Max(8, Mathf.CeilToInt(L / 0.5f));
            for (int k = 0; k < cnt; k++) dense.Add(Hermite(P[a], m0, P[b], m1, k / (float)cnt));
        }

        // 3. batas dan skala (seragam, di tengah)
        float minX = float.MaxValue, maxX = float.MinValue, minZ = float.MaxValue, maxZ = float.MinValue;
        for (int i = 0; i < dense.Count; i++)
        {
            Vector2 d = dense[i];
            if (d.x < minX) minX = d.x;
            if (d.x > maxX) maxX = d.x;
            if (d.y < minZ) minZ = d.y;
            if (d.y > maxZ) maxZ = d.y;
        }
        float span = Mathf.Max(1f, Mathf.Max(maxX - minX, maxZ - minZ));
        mapCx = (minX + maxX) * 0.5f; mapCz = (minZ + maxZ) * 0.5f;
        mapScaleN = (1f - 2f * mapPaddingFrac) / span;

        // 4. lebar jalan di peta (px tekstur), dibatasi supaya tikungan rapat tetap terbaca
        int N = Mathf.Clamp(mapTexSize, 128, 1024);
        float roadW = mapRoadWidth;
        if (roadW <= 0f)
        {
            var tv = FindFirstObjectByType<TrackVisualizer>();
            roadW = tv != null ? tv.roadWidth : 12f;
        }
        float rad = Mathf.Clamp(0.5f * roadW * mapScaleN * N * 0.6f, 3.2f * N / 320f, 8f * N / 320f);
        float outline = 2.2f * N / 320f;

        // 5. raster: stempel lingkaran sepanjang kurva (lapisan garis tepi dan isi)
        var ao = new float[N * N];
        var af = new float[N * N];
        for (int i = 0; i < dense.Count; i++)
        {
            float cx = (0.5f + (dense[i].x - mapCx) * mapScaleN) * N;
            float cy = (0.5f + (dense[i].y - mapCz) * mapScaleN) * N;
            Stamp(ao, N, cx, cy, rad + outline);
            Stamp(af, N, cx, cy, rad);
        }
        var pix = new Color32[N * N];
        Color oc = mapOutlineColor, fc = mapRoadColor;
        for (int i = 0; i < pix.Length; i++)
        {
            float fo = ao[i], ff = af[i];
            if (fo <= 0f && ff <= 0f) { pix[i] = new Color32(0, 0, 0, 0); continue; }
            float r = oc.r * (1f - ff) + fc.r * ff;
            float g = oc.g * (1f - ff) + fc.g * ff;
            float b = oc.b * (1f - ff) + fc.b * ff;
            float a = Mathf.Max(fo * oc.a, ff);
            pix[i] = new Color32((byte)(r * 255f), (byte)(g * 255f), (byte)(b * 255f), (byte)(a * 255f));
        }

        if (mapTex == null || mapTex.width != N)
        {
            if (mapTex != null) Destroy(mapTex);
            mapTex = new Texture2D(N, N, TextureFormat.RGBA32, false);
            mapTex.filterMode = FilterMode.Bilinear;
            mapTex.wrapMode = TextureWrapMode.Clamp;
        }
        mapTex.SetPixels32(pix);
        mapTex.Apply();
    }

    // ikon panah drone: ArrowCount gambar, tiap satu diputar searah jarum jam (tanpa memutar GUI)
    static bool InTri(float px, float py, float ax, float ay, float bx, float by, float cx, float cy)
    {
        float d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by);
        float d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy);
        float d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay);
        bool neg = d1 < 0f || d2 < 0f || d3 < 0f;
        bool pos = d1 > 0f || d2 > 0f || d3 > 0f;
        return !(neg && pos);
    }

    static bool InArrow(float u, float v, float k)
    {
        // kepala panah menunjuk ke atas (v+): ujung, kiri, takik, kanan
        return InTri(u, v, 0f, k, -0.72f * k, -0.85f * k, 0f, -0.45f * k)
            || InTri(u, v, 0f, k, 0.72f * k, -0.85f * k, 0f, -0.45f * k);
    }

    static void MakeArrows()
    {
        const int n = 40;
        arrows = new Texture2D[ArrowCount];
        Color fill = new Color(1f, 0.45f, 0.08f, 1f);
        for (int ai = 0; ai < ArrowCount; ai++)
        {
            float th = ai * (2f * Mathf.PI / ArrowCount);
            float cs = Mathf.Cos(th), sn = Mathf.Sin(th);
            var t = new Texture2D(n, n, TextureFormat.RGBA32, false);
            t.filterMode = FilterMode.Bilinear;
            t.wrapMode = TextureWrapMode.Clamp;
            var px = new Color32[n * n];
            for (int y = 0; y < n; y++)
                for (int x = 0; x < n; x++)
                {
                    int inFill = 0, inOut = 0;
                    for (int sy = 0; sy < 3; sy++)
                        for (int sx = 0; sx < 3; sx++)
                        {
                            float u = ((x + (sx + 0.5f) / 3f) / n) * 2f - 1f;
                            float v = ((y + (sy + 0.5f) / 3f) / n) * 2f - 1f;
                            // balik putaran: koordinat piksel -> kerangka panah yang menunjuk ke atas
                            float lu = u * cs - v * sn, lv = u * sn + v * cs;
                            if (InArrow(lu, lv, 0.70f)) inFill++;
                            if (InArrow(lu, lv, 0.92f)) inOut++;
                        }
                    float af = inFill / 9f, ao = inOut / 9f;
                    if (ao <= 0f) { px[y * n + x] = new Color32(0, 0, 0, 0); continue; }
                    float r = 1f * (1f - af) + fill.r * af;
                    float g = 1f * (1f - af) + fill.g * af;
                    float b = 1f * (1f - af) + fill.b * af;
                    px[y * n + x] = new Color32((byte)(r * 255f), (byte)(g * 255f), (byte)(b * 255f), (byte)(Mathf.Max(ao, af) * 255f));
                }
            t.SetPixels32(px);
            t.Apply();
            arrows[ai] = t;
        }
    }

    // ------------------------------------------------------------------
    void Dot(Vector2 p, float diameter, Color c)
    {
        GUI.color = c;
        GUI.DrawTexture(new Rect(p.x - diameter * 0.5f, p.y - diameter * 0.5f, diameter, diameter), circle);
        GUI.color = Color.white;
    }

    // dunia (x, z) -> koordinat layar (virtual) di dalam rect peta; utara (+Z) di atas
    Vector2 ToScreen(Rect r, float wx, float wz)
    {
        float nx = 0.5f + (wx - mapCx) * mapScaleN;
        float nz = 0.5f + (wz - mapCz) * mapScaleN;
        return new Vector2(r.x + nx * r.width, r.y + (1f - nz) * r.height);
    }

    void DrawMinimap(Rect r)
    {
        FillRect(r, Bg);
        if (Event.current.type != EventType.Repaint) return;
        if (mapTex == null) return;

        GUI.color = Color.white;
        GUI.DrawTexture(r, mapTex);
        GUI.Label(new Rect(r.x + 6f, r.y + 2f, 160f, 16f), "Peta lintasan", small);

        // jejak terbang (opsional)
        if (showTrail)
            for (int i = 0; i < trail.Count; i++)
                Dot(ToScreen(r, trail[i].x, trail[i].y), 3f, new Color(Cyan.r, Cyan.g, Cyan.b, 0.7f));

        // Start: kotak putih-hitam
        if (track.startPoint != null)
        {
            Vector3 sp3 = track.startPoint.position;
            Vector2 sp = ToScreen(r, sp3.x, sp3.z);
            FillRect(new Rect(sp.x - 5f, sp.y - 5f, 10f, 10f), Color.white);
            FillRect(new Rect(sp.x - 5f, sp.y - 5f, 5f, 5f), Color.black);
            FillRect(new Rect(sp.x, sp.y, 5f, 5f), Color.black);
        }

        // gerbang: putih = belum, hijau = sudah lewat (putaran ini), oranye besar = target
        int n = track.GateCount;
        for (int i = 0; i < n; i++)
        {
            Transform g = track.gates[i];
            if (g == null) continue;
            Vector2 p = ToScreen(r, g.position.x, g.position.z);
            bool passed = i < track.NextIndex;
            bool next = i == track.NextIndex;
            float d = next ? 11f : 7f;
            Dot(p, d + 3f, new Color(0f, 0f, 0f, 0.85f));
            Dot(p, d, next ? Warn : (passed ? Good : Color.white));
        }

        // drone: ikon panah menghadap arah terbang
        Vector3 dp = agent.transform.position;
        Vector2 dm = ToScreen(r, dp.x, dp.z);
        dm.x = Mathf.Clamp(dm.x, r.x + 8f, r.xMax - 8f);
        dm.y = Mathf.Clamp(dm.y, r.y + 8f, r.yMax - 8f);
        float yaw = agent.transform.eulerAngles.y;
        yaw = yaw - 360f * Mathf.Floor(yaw / 360f);
        int ai = Mathf.RoundToInt(yaw / (360f / ArrowCount)) % ArrowCount;
        const float sz = 30f;
        GUI.color = Color.white;
        GUI.DrawTexture(new Rect(dm.x - sz * 0.5f, dm.y - sz * 0.5f, sz, sz), arrows[ai]);
    }
}
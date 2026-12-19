#if UNITY_EDITOR
// EvalHUDSetup.cs -- menu Tools > Drone > Tambah Eval HUD ke scene.
// Menambahkan komponen EvalHUD ke objek TrackManager (TrackArea) di scene yang sedang terbuka.

using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class EvalHUDSetup
{
    [MenuItem("Tools/Drone/Tambah Eval HUD ke scene")]
    static void Add()
    {
        var existing = Object.FindFirstObjectByType<EvalHUD>();
        if (existing != null)
        {
            Selection.activeObject = existing.gameObject;
            EditorUtility.DisplayDialog("Eval HUD", "EvalHUD sudah ada di scene ini (objek: " + existing.gameObject.name + ").", "OK");
            return;
        }
        var tm = Object.FindFirstObjectByType<TrackManager>();
        GameObject host = tm != null ? tm.gameObject : new GameObject("EvalHUD");
        if (tm == null) Undo.RegisterCreatedObjectUndo(host, "Tambah Eval HUD");
        Undo.AddComponent<EvalHUD>(host);
        Selection.activeObject = host;
        EditorSceneManager.MarkSceneDirty(host.scene);
        Debug.Log("[EvalHUD] Komponen ditambahkan ke '" + host.name + "'. Tekan Play untuk melihat HUD.");
    }
}
#endif

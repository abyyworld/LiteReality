// RoomCall bridge: edit a room-call room's physics in Unity and publish it to the live link.
//
// RoomCall > Import Room...      pick Assets/RoomCallData/<label>/scene_splat.xml (from
//                                scripts/unity/export_room.py); every MuJoCo body and geom becomes a
//                                GameObject you can move, rotate, resize, delete or duplicate.
// RoomCall > Add Movable Box     a new grabbable object (1 kg box) in the selected room.
// RoomCall > Write Physics       writes the edits back into scene_splat.xml (same file).
// RoomCall > Publish To Link     Write Physics, then adds the room to the live link's room picker
//                                (`litereality roomcall <xml> --library --label <label>`).
//
// Frames: MuJoCo is right-handed Z-up, Unity left-handed Y-up. A point (x, y, z) maps to
// (x, z, y) both ways; a quaternion (w, x, y, z) maps to Unity (-x, -z, -y, w) and back.
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Xml;
using UnityEditor;
using UnityEngine;

namespace RoomCall
{
    public static class RoomCallBridge
    {
        static readonly CultureInfo C = CultureInfo.InvariantCulture;

        // ---- conversions ------------------------------------------------------------------
        static float[] F(string s, params float[] d) =>
            string.IsNullOrEmpty(s) ? d : s.Split((char[])null, System.StringSplitOptions.RemoveEmptyEntries)
                                            .Select(v => float.Parse(v, C)).ToArray();
        static string S(params float[] v) => string.Join(" ", v.Select(x => x.ToString("0.#####", C)));
        static Vector3 P(float[] p) => new Vector3(p[0], p[2], p[1]);
        static float[] P(Vector3 v) => new[] { v.x, v.z, v.y };
        static Quaternion Q(float[] q) => new Quaternion(-q[1], -q[3], -q[2], q[0]);
        static float[] Q(Quaternion q) => new[] { q.w, -q.x, -q.z, -q.y };

        // ---- import -----------------------------------------------------------------------
        [MenuItem("RoomCall/Import Room...")]
        static void Import()
        {
            var path = EditorUtility.OpenFilePanel("scene_splat.xml", "Assets/RoomCallData", "xml");
            if (string.IsNullOrEmpty(path)) return;
            var doc = new XmlDocument();
            doc.Load(path);
            var label = Path.GetFileName(Path.GetDirectoryName(path));
            var root = new GameObject($"RoomCall_{label}");
            var room = root.AddComponent<RoomCallRoom>();
            room.xmlPath = path;
            room.label = label;
            var world = doc.SelectSingleNode("/mujoco/worldbody");
            Build(world, root.transform, true);
            Undo.RegisterCreatedObjectUndo(root, "Import RoomCall room");
            Selection.activeGameObject = root;
            UnityEngine.Debug.Log($"RoomCall: imported {label}. Add the splats with Tools > Gaussian Splats " +
                                  "> Create GaussianSplatAsset on room.ply (aras-p UnityGaussianSplatting).");
        }

        static void Build(XmlNode node, Transform parent, bool isWorld)
        {
            foreach (XmlNode ch in node.ChildNodes)
            {
                if (ch.NodeType != XmlNodeType.Element) continue;
                var e = (XmlElement)ch;
                if (e.Name == "geom") MakeGeom(e, parent);
                else if (e.Name == "body") MakeBody(e, parent);
            }
        }

        static void MakeBody(XmlElement e, Transform parent)
        {
            var go = new GameObject(e.GetAttribute("name"));
            go.transform.SetParent(parent, false);
            go.transform.localPosition = P(F(e.GetAttribute("pos"), 0, 0, 0));
            go.transform.localRotation = Q(F(e.GetAttribute("quat"), 1, 0, 0, 0));
            var b = go.AddComponent<RoomCallBody>();
            b.mjName = e.GetAttribute("name");
            b.free = e.SelectSingleNode("freejoint") != null;
            b.hinged = e.SelectSingleNode("joint[@type='hinge']") != null;
            Build(e, go.transform, false);
        }

        static void MakeGeom(XmlElement e, Transform parent)
        {
            var type = e.HasAttribute("type") ? e.GetAttribute("type") : "sphere";
            var visualOnly = e.GetAttribute("contype") == "0" && e.GetAttribute("conaffinity") == "0";
            GameObject go;
            if (type == "box")
            {
                go = GameObject.CreatePrimitive(PrimitiveType.Cube);
                var s = F(e.GetAttribute("size"), 0.05f, 0.05f, 0.05f);
                go.transform.localScale = new Vector3(2 * s[0], 2 * s[2], 2 * s[1]);
            }
            else go = new GameObject();
            go.name = e.GetAttribute("name");
            go.transform.SetParent(parent, false);
            go.transform.localPosition = P(F(e.GetAttribute("pos"), 0, 0, 0));
            go.transform.localRotation = Q(F(e.GetAttribute("quat"), 1, 0, 0, 0));
            var g = go.AddComponent<RoomCallGeom>();
            g.mjName = go.name;
            g.type = type;
            g.mass = e.HasAttribute("mass") ? float.Parse(e.GetAttribute("mass"), C) : -1;
            g.friction = F(e.GetAttribute("friction"), 0.55f, 0.03f, 0.005f)[0];
            if (visualOnly) go.SetActive(false);   // photo meshes etc.: kept, not shown
        }

        // ---- edit helpers -----------------------------------------------------------------
        [MenuItem("RoomCall/Add Movable Box")]
        static void AddBox()
        {
            var room = Selection.activeGameObject ? Selection.activeGameObject.GetComponentInParent<RoomCallRoom>()
                                                  : Object.FindFirstObjectByType<RoomCallRoom>();
            if (!room) { EditorUtility.DisplayDialog("RoomCall", "Import a room first.", "OK"); return; }
            var n = 0;
            while (room.transform.Find($"Object{n}")) n++;
            var go = new GameObject($"Object{n}");
            go.transform.SetParent(room.transform, false);
            go.transform.localPosition = new Vector3(0, 1, 0);
            var b = go.AddComponent<RoomCallBody>();
            b.mjName = go.name; b.free = true;
            var box = GameObject.CreatePrimitive(PrimitiveType.Cube);
            box.name = $"{go.name}_0";
            box.transform.SetParent(go.transform, false);
            box.transform.localScale = Vector3.one * 0.2f;
            var g = box.AddComponent<RoomCallGeom>();
            g.mjName = box.name; g.type = "box"; g.mass = 1; g.friction = 0.55f;
            Undo.RegisterCreatedObjectUndo(go, "Add RoomCall box");
            Selection.activeGameObject = go;
        }

        // ---- export -----------------------------------------------------------------------
        [MenuItem("RoomCall/Write Physics")]
        public static RoomCallRoom Write()
        {
            var room = Selection.activeGameObject ? Selection.activeGameObject.GetComponentInParent<RoomCallRoom>()
                                                  : Object.FindFirstObjectByType<RoomCallRoom>();
            if (!room) { EditorUtility.DisplayDialog("RoomCall", "Import a room first.", "OK"); return null; }
            var doc = new XmlDocument();
            doc.Load(room.xmlPath);
            var world = (XmlElement)doc.SelectSingleNode("/mujoco/worldbody");
            var bodies = room.GetComponentsInChildren<RoomCallBody>(true).ToDictionary(b => b.mjName);
            var geoms = room.GetComponentsInChildren<RoomCallGeom>(true).ToDictionary(g => g.mjName);
            // deleted in Unity -> deleted here
            foreach (var e in world.SelectNodes(".//body|.//geom").Cast<XmlElement>().ToList())
            {
                var name = e.GetAttribute("name");
                var gone = e.Name == "body" ? !bodies.ContainsKey(name) : !geoms.ContainsKey(name);
                if (gone && !string.IsNullOrEmpty(name)) e.ParentNode.RemoveChild(e);
            }
            var known = new HashSet<string>(world.SelectNodes(".//body|.//geom").Cast<XmlElement>()
                                                 .Select(e => e.GetAttribute("name")));
            // new in Unity -> appended here
            foreach (var b in bodies.Values.Where(b => !known.Contains(b.mjName)))
            {
                var parent = b.transform.parent.GetComponent<RoomCallBody>();
                var host = parent ? (XmlElement)world.SelectSingleNode($".//body[@name='{parent.mjName}']") : world;
                var e = doc.CreateElement("body");
                e.SetAttribute("name", b.mjName);
                if (b.free) { var j = doc.CreateElement("freejoint"); j.SetAttribute("name", b.mjName + "_free"); e.AppendChild(j); }
                host.AppendChild(e);
                known.Add(b.mjName);
            }
            foreach (var g in geoms.Values.Where(g => !known.Contains(g.mjName)))
            {
                var parent = g.transform.parent.GetComponent<RoomCallBody>();
                var host = parent ? (XmlElement)world.SelectSingleNode($".//body[@name='{parent.mjName}']") : world;
                var e = doc.CreateElement("geom");
                e.SetAttribute("name", g.mjName);
                e.SetAttribute("type", g.type);
                host.AppendChild(e);
            }
            // every pose, size, mass and friction from Unity
            foreach (var b in bodies.Values)
            {
                var e = (XmlElement)world.SelectSingleNode($".//body[@name='{b.mjName}']");
                foreach (var a in new[] { "euler", "axisangle", "xyaxes", "zaxis" }) e.RemoveAttribute(a);
                e.SetAttribute("pos", S(P(b.transform.localPosition)));
                e.SetAttribute("quat", S(Q(b.transform.localRotation)));
            }
            foreach (var g in geoms.Values)
            {
                var e = (XmlElement)world.SelectSingleNode($".//geom[@name='{g.mjName}']");
                if (g.type == "mesh" || g.type == "plane") continue;   // left exactly as scanned
                foreach (var a in new[] { "euler", "axisangle", "xyaxes", "zaxis", "fromto" }) e.RemoveAttribute(a);
                e.SetAttribute("pos", S(P(g.transform.localPosition)));
                e.SetAttribute("quat", S(Q(g.transform.localRotation)));
                if (g.type == "box")
                {
                    var s = g.transform.localScale;
                    e.SetAttribute("size", S(s.x / 2, s.z / 2, s.y / 2));
                }
                if (g.mass >= 0) { e.RemoveAttribute("density"); e.SetAttribute("mass", g.mass.ToString("0.###", C)); }
                var fr = F(e.GetAttribute("friction"), 0.55f, 0.03f, 0.005f);
                fr[0] = g.friction;
                e.SetAttribute("friction", S(fr));
            }
            doc.Save(room.xmlPath);
            UnityEngine.Debug.Log($"RoomCall: wrote {room.xmlPath}");
            return room;
        }

        [MenuItem("RoomCall/Publish To Link")]
        static void Publish()
        {
            var room = Write();
            if (!room) return;
            var info = JsonUtility.FromJson<RoomInfo>(File.ReadAllText(Path.Combine(Path.GetDirectoryName(room.xmlPath), "room.json")));
            var psi = new ProcessStartInfo("/bin/zsh",
                $"-lc \"cd '{info.repo}' && uv run --frozen litereality roomcall '{room.xmlPath}' --library --label {room.label}\"")
            { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false };
            using var p = Process.Start(psi);
            var output = p.StandardOutput.ReadToEnd() + p.StandardError.ReadToEnd();
            p.WaitForExit();
            UnityEngine.Debug.Log($"RoomCall publish ({p.ExitCode}):\n{output}");
        }

        [System.Serializable] class RoomInfo { public string label, bundle, repo; }
    }
}

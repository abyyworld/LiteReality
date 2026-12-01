// Kept by the RoomCall bridge on imported objects (see Editor/RoomCallBridge.cs).
using UnityEngine;

namespace RoomCall
{
    /// A MuJoCo geom (collision shape). Resize a box with its Scale; mass < 0 keeps the density.
    public class RoomCallGeom : MonoBehaviour
    {
        public string mjName;
        public string type = "box";
        public float mass = -1;
        [Range(0, 2)] public float friction = 0.55f;
    }
}

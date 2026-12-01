// Kept by the RoomCall bridge on imported objects (see Editor/RoomCallBridge.cs).
using UnityEngine;

namespace RoomCall
{
    /// A MuJoCo body. free: anyone in the call can grab it. hinged: a door or lid.
    public class RoomCallBody : MonoBehaviour
    {
        public string mjName;
        public bool free;
        public bool hinged;
    }
}

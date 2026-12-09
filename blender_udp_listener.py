"""Run inside Blender's Scripting tab to drive a test armature/empty from Neo ASL UDP (127.0.0.1:9999)."""
import json
import socket
import bpy

UDP_IP = "127.0.0.1"
UDP_PORT = 9999


class NEO_OT_AslUdpListener(bpy.types.Operator):
    bl_idname = "neo.asl_udp_listener"
    bl_label = "Neo ASL UDP Listener"
    _timer = None
    _sock = None

    def modal(self, context, event):
        if event.type == "ESC":
            self.cancel(context)
            return {"CANCELLED"}
        if event.type == "TIMER" and self._sock:
            try:
                data, _ = self._sock.recvfrom(65535)
                pkt = json.loads(data.decode("utf-8"))
                hands = pkt.get("hands") or []
                obj = context.active_object
                if obj and hands and len(hands[0]) >= 3:
                    # Map wrist/index tip delta to test object rotation/location
                    obj.rotation_euler[2] = float(hands[0][0]) * 1.2
                    obj.rotation_euler[0] = float(hands[0][1]) * 1.2
            except BlockingIOError:
                pass
            except Exception as exc:
                print("Neo ASL UDP error:", exc)
        return {"PASS_THROUGH"}

    def execute(self, context):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((UDP_IP, UDP_PORT))
        self._sock.setblocking(False)
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.03, window=context.window)
        wm.modal_handler_add(self)
        print(f"Neo ASL UDP Listener active on {UDP_IP}:{UDP_PORT} (press ESC to stop)")
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
        if self._sock:
            self._sock.close()


def register():
    bpy.utils.register_class(NEO_OT_AslUdpListener)


if __name__ == "__main__":
    register()
    bpy.ops.neo.asl_udp_listener()

#!/usr/bin/env python3
"""
지오펜스 노드
- /fix (NavSatFix, RTK 위경도) 구독
- 차량이 지정 구역(원형/다각형) 안에 있으면 블러 활성화 신호 발행
- /blur_active (std_msgs/Bool): 지금 블러를 켜야 하면 True
- /geofence_zone (std_msgs/String): 현재 안에 있는 구역 이름 (없으면 "")

경계에서 fix가 미세하게 튀어 on/off가 깜빡이는 것을 막기 위해
hysteresis를 적용한다: 한 번 진입하면 이탈 판정 기준을 조금 더 넓게 잡는다.
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Bool, String


def haversine_m(lat1, lon1, lat2, lon2):
    """두 위경도 사이 거리 [m] (지구를 구로 근사)."""
    R = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def point_in_polygon(lat, lon, poly):
    """
    ray casting 알고리즘으로 (lat, lon)이 다각형 안인지 판정.
    poly: [[lat, lon], [lat, lon], ...]
    작은 구역에서는 위경도를 평면좌표처럼 다뤄도 오차가 무시할 수준.
    """
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        yi, xi = poly[i][0], poly[i][1]
        yj, xj = poly[j][0], poly[j][1]
        intersect = ((yi > lat) != (yj > lat)) and \
            (lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-15) + xi)
        if intersect:
            inside = not inside
        j = i
    return inside


class GeofenceNode(Node):
    def __init__(self):
        super().__init__('geofence_node')

        # ---- 파라미터 선언 ----
        # hysteresis: 진입은 반경 그대로, 이탈은 (반경 + margin_m)을 벗어나야 인정
        self.declare_parameter('exit_margin_m', 3.0)
        # 유효 fix만 사용할지 (RTK Fixed/Float 등). 0이면 모든 status 허용.
        # NavSatStatus: NO_FIX=-1. 기본은 fix 있는 것만.
        self.declare_parameter('require_fix', True)

        # 구역 정의는 YAML에서 파라미터로 로드.
        # 형식이 중첩이라 개별 파라미터로 풀어서 선언한다.
        #   zones.<name>.type        : "circle" | "polygon"
        #   zones.<name>.center      : [lat, lon]        (circle)
        #   zones.<name>.radius_m    : float             (circle)
        #   zones.<name>.points      : [lat,lon,lat,lon] (polygon, 평탄화)
        self.declare_parameter('zone_names', [''])

        self.exit_margin = self.get_parameter(
            'exit_margin_m').get_parameter_value().double_value
        self.require_fix = self.get_parameter(
            'require_fix').get_parameter_value().bool_value

        self.zones = self._load_zones()
        if not self.zones:
            self.get_logger().warn(
                "[Geofence] 로드된 구역이 없습니다. YAML 파라미터를 확인하세요.")
        else:
            names = ", ".join(z['name'] for z in self.zones)
            self.get_logger().info(f"[Geofence] {len(self.zones)}개 구역 로드: {names}")

        # 현재 안에 들어와 있는 구역 이름 (없으면 None) — hysteresis용 상태
        self.current_zone = None

        # latch(transient_local) QoS:
        # 상태가 바뀔 때만 발행하므로, 나중에 구독을 켜도 마지막 값을
        # 받을 수 있어야 한다(블러 노드/echo가 늦게 붙어도 현재 상태 획득).
        # 구독자도 동일한 durability(transient_local)로 구독해야 latch가 적용됨:
        #   ros2 topic echo /blur_active --qos-durability transient_local
        latched_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.blur_pub = self.create_publisher(Bool, 'blur_active', latched_qos)
        self.zone_pub = self.create_publisher(
            String, 'geofence_zone', latched_qos)

        self.sub = self.create_subscription(
            NavSatFix, 'fix', self.on_fix, 10)

        # 시작 시 명시적으로 OFF 발행
        self._publish(False, None)

    def _load_zones(self):
        names = self.get_parameter(
            'zone_names').get_parameter_value().string_array_value
        zones = []
        for name in names:
            if not name:
                continue
            prefix = f'zones.{name}'
            self.declare_parameter(f'{prefix}.type', 'circle')
            ztype = self.get_parameter(
                f'{prefix}.type').get_parameter_value().string_value

            if ztype == 'circle':
                self.declare_parameter(f'{prefix}.center', [0.0, 0.0])
                self.declare_parameter(f'{prefix}.radius_m', 0.0)
                center = self.get_parameter(
                    f'{prefix}.center').get_parameter_value().double_array_value
                radius = self.get_parameter(
                    f'{prefix}.radius_m').get_parameter_value().double_value
                if len(center) < 2 or radius <= 0:
                    self.get_logger().warn(
                        f"[Geofence] 구역 '{name}' 설정 불완전, 건너뜀")
                    continue
                zones.append({
                    'name': name, 'type': 'circle',
                    'lat': center[0], 'lon': center[1], 'radius': radius,
                })

            elif ztype == 'polygon':
                self.declare_parameter(f'{prefix}.points', [0.0])
                flat = self.get_parameter(
                    f'{prefix}.points').get_parameter_value().double_array_value
                if len(flat) < 6 or len(flat) % 2 != 0:
                    self.get_logger().warn(
                        f"[Geofence] 구역 '{name}' 다각형 좌표 부족(최소 3점), 건너뜀")
                    continue
                pts = [[flat[i], flat[i + 1]]
                       for i in range(0, len(flat), 2)]
                zones.append({
                    'name': name, 'type': 'polygon', 'points': pts,
                })
            else:
                self.get_logger().warn(
                    f"[Geofence] 구역 '{name}' 알 수 없는 type '{ztype}', 건너뜀")
        return zones

    def _in_zone(self, zone, lat, lon, is_current):
        """
        차량이 이 구역 안인지 판정.
        is_current=True(이미 이 구역 안에 있던 상태)면 이탈 판정에
        margin을 더해 경계에서 깜빡임을 방지(hysteresis).
        """
        if zone['type'] == 'circle':
            d = haversine_m(lat, lon, zone['lat'], zone['lon'])
            r = zone['radius'] + (self.exit_margin if is_current else 0.0)
            return d <= r
        else:  # polygon (다각형은 margin 미적용; 필요 시 버퍼링 확장 가능)
            return point_in_polygon(lat, lon, zone['points'])

    def on_fix(self, msg: NavSatFix):
        # 유효하지 않은 fix는 무시 (설정 시)
        if self.require_fix and msg.status.status < 0:
            return
        # NaN 방어
        if math.isnan(msg.latitude) or math.isnan(msg.longitude):
            return

        lat, lon = msg.latitude, msg.longitude

        # 1) 현재 구역에 여전히 있는지 먼저 확인 (hysteresis 우선)
        if self.current_zone is not None:
            z = next((z for z in self.zones
                      if z['name'] == self.current_zone), None)
            if z and self._in_zone(z, lat, lon, is_current=True):
                return  # 상태 유지, 재발행 불필요
            # 이탈함 → 아래에서 다른 구역 재탐색

        # 2) 어떤 구역에든 들어가는지 탐색
        hit = None
        for z in self.zones:
            if self._in_zone(z, lat, lon, is_current=False):
                hit = z['name']
                break

        # 3) 상태 변화 시에만 발행
        if hit != self.current_zone:
            self.current_zone = hit
            self._publish(hit is not None, hit)

    def _publish(self, active, zone_name):
        self.blur_pub.publish(Bool(data=active))
        self.zone_pub.publish(String(data=zone_name or ""))
        if active:
            self.get_logger().info(
                f"[Geofence] 진입 → 블러 ON  (구역: {zone_name})")
        else:
            self.get_logger().info("[Geofence] 이탈 → 블러 OFF")


def main(args=None):
    rclpy.init(args=args)
    node = GeofenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
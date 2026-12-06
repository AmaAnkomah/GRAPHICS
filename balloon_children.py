import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import numpy as np


# Unbind default Matplotlib shortcuts on 'p' (pan) and 'r' (reset view)
for _k, _key in [('keymap.pan', 'p'), ('keymap.home', 'r')]:
    if _key in plt.rcParams.get(_k, []):
        plt.rcParams[_k] = [k for k in plt.rcParams[_k] if k != _key]


view_width, height = 12.0, 6.0
world_width = 46.0
track_y = 1.44

# Zone 1: Home (camera x = 0..12)
home_cam_x = 0.0
home_x = 4.6
home_door_x = 5.15
home_stop_x = 8.4

# Zone 2: Playground (camera x = 18.5..30.5) -> distance from Home = ~19.35 (longer)
play_cam_x = 18.5
play_center_x = 24.5

# Zone 3: Train Station & Right Tunnel (camera x = 31.5..43.5) -> distance from Playground = 13.0 (shorter)
train_cam_x = 31.5
play_stop_x = 37.5
tunnel_x = 41.6

stars = [
    (0.8, 5.3, 0.7), (1.6, 4.8, 0.95), (2.4, 5.5, 0.65), (3.3, 4.9, 0.8),
    (4.1, 5.4, 1.0), (5.0, 4.6, 0.75), (5.9, 5.2, 0.9), (6.8, 4.4, 0.7),
    (7.6, 5.5, 0.85), (8.4, 4.9, 0.65), (9.3, 5.4, 0.95), (10.7, 5.2, 0.8),
    (11.4, 4.5, 0.9), (1.1, 3.9, 0.6), (3.8, 3.8, 0.75), (6.3, 3.6, 0.7),
    (8.9, 3.7, 0.85), (11.1, 3.4, 0.65),
]

fireflies = [
    (13.2, 1.5, 0.0), (16.4, 1.7, 1.3), (20.8, 1.6, 0.4),
    (23.6, 1.8, 1.9), (26.5, 1.5, 2.7), (29.2, 1.7, 0.9),
]

butterflies = [
    (14.5, 1.55, 0.4, '#FFB703'),
    (21.5, 1.70, 1.2, '#FF6B9D'),
    (25.8, 1.80, 2.1, '#FB8500'),
    (28.4, 1.60, 2.9, '#9B5DE5'),
]

_rng = np.random.default_rng(42)
grass_blades = []
for _gx_base in np.arange(0.8, world_width - 1.5, 1.15):
    if 3.8 <= _gx_base <= 5.5:
        continue
    for _ in range(4):
        grass_blades.append((
            float(_gx_base + _rng.uniform(-0.14, 0.14)),
            float(_rng.uniform(0.06, 0.14)),
            float(_rng.uniform(-0.05, 0.05)),
        ))

raindrops = [
    (
        float(_rng.uniform(0.0, view_width + 2.0)),
        float(_rng.uniform(0.0, height + 1.0)),
        float(_rng.uniform(0.22, 0.36)),
        float(_rng.uniform(0.9, 1.25)),
    )
    for _ in range(95)
]


def lerp(a, b, t):
    """Linearly interpolate between scalar or RGB tuples a and b."""
    if isinstance(a, tuple):
        return tuple(float(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))
    return float(a + (b - a) * t)


def front_hill_y(x):
    """Ground elevation along the foreground meadow path across the full world."""
    return 0.96 + 0.09 * np.sin(0.42 * x + 0.4) + 0.04 * np.cos(0.85 * x)


def celestial_center(t, cam_x=0.0):
    """Center coordinates of the clickable sun/moon body in current camera view."""
    return cam_x + view_width - 1.85, height - 1.35 + 0.03 * np.sin(0.06 * t)


def draw_sky_and_landscape(ax, day_blend=1.0, rain=0.0):
    """Draw the wide-world sky, distant hills, spanning railway track, home, playground, and station."""
    artists = []
    sunrise_glow = np.sin(np.pi * day_blend)
    storm_dim = 0.42 * rain

    bands = 90
    for i, c in enumerate(np.linspace(0, 1, bands)):
        night_rgb = (
            0.03 + 0.09 * (1 - c) ** 1.4,
            0.05 + 0.13 * (1 - c) ** 1.2,
            0.13 + 0.24 * (1 - c),
        )
        day_rgb = (
            0.22 + 0.44 * (1 - c) ** 1.3,
            0.54 + 0.34 * (1 - c) ** 1.1,
            0.88 + 0.10 * (1 - c),
        )
        r, g, b = lerp(night_rgb, day_rgb, day_blend)
        r = min(1.0, r + 0.34 * sunrise_glow * (1 - c) ** 1.3)
        g = min(1.0, g + 0.16 * sunrise_glow * (1 - c) ** 1.5)

        storm_rgb = lerp((0.04, 0.06, 0.11), (0.28, 0.35, 0.44), day_blend)
        r, g, b = lerp((r, g, b), storm_rgb, storm_dim)

        artists.append(ax.add_patch(patches.Rectangle(
            (-2.0, i * (height / bands)),
            world_width + 4.0,
            height / bands + 0.01,
            facecolor=(r, g, b),
            edgecolor='none',
            zorder=0,
        )))

    x = np.linspace(-2.0, world_width + 2.0, 1000)

    far_color = lerp((0.043, 0.098, 0.173), (0.310, 0.616, 0.412), day_blend)
    far_color = lerp(far_color, (0.09, 0.15, 0.20), 0.35 * rain)
    far_hill = 1.85 + 0.32 * np.sin(0.26 * x + 1.2) + 0.14 * np.cos(0.52 * x)
    artists.append(ax.fill_between(x, 0, far_hill, facecolor=far_color, zorder=2))

    mid_color = lerp((0.055, 0.141, 0.188), (0.239, 0.545, 0.357), day_blend)
    mid_color = lerp(mid_color, (0.08, 0.15, 0.18), 0.35 * rain)
    mid_hill = 1.58 + 0.20 * np.sin(0.30 * x + 2.5)
    artists.append(ax.fill_between(x, 0, mid_hill, facecolor=mid_color, zorder=3))

    trunk_color = lerp((0.035, 0.082, 0.110), (0.290, 0.196, 0.133), day_blend)
    pine_dark = lerp((0.039, 0.118, 0.141), (0.145, 0.427, 0.294), day_blend)
    pine_light = lerp((0.051, 0.153, 0.180), (0.180, 0.502, 0.341), day_blend)

    tree_positions = [
        1.1, 2.3, 9.8,
        12.4, 15.2, 17.8,
        19.6, 29.4,
        33.5, 35.1, 40.3,
    ]
    for i, tx in enumerate(tree_positions):
        ty = 1.58 + 0.20 * np.sin(0.30 * tx + 2.5) - 0.04
        scale = 0.8 + 0.35 * ((i * 7) % 3) / 2.0
        artists.append(ax.add_patch(patches.Rectangle(
            (tx - 0.03 * scale, ty - 0.08 * scale),
            0.06 * scale,
            0.18 * scale,
            facecolor=trunk_color,
            edgecolor='none',
            zorder=3.2,
        )))
        for tier, (w_fac, y_off, h_fac) in enumerate([(0.24, 0.05, 0.42), (0.17, 0.26, 0.36)]):
            artists.append(ax.add_patch(patches.Polygon(
                [
                    (tx, ty + (y_off + h_fac) * scale),
                    (tx - w_fac * scale, ty + y_off * scale),
                    (tx + w_fac * scale, ty + y_off * scale),
                ],
                closed=True,
                facecolor=pine_dark if tier == 0 else pine_light,
                edgecolor='none',
                zorder=3.3 + 0.05 * tier,
            )))

    # Railway track spans continuously behind Home and Playground from the right tunnel
    artists.extend(draw_train_track_and_station(ax, day_blend, rain))

    # Home garden (Zone 1) and Playground structures (Zone 2) in front of the background track
    artists.extend(draw_home_garden(ax, day_blend))
    artists.extend(draw_playground(ax, day_blend))

    near_color = lerp((0.067, 0.176, 0.141), (0.169, 0.576, 0.282), day_blend)
    near_color = lerp(near_color, (0.07, 0.19, 0.14), 0.25 * rain)
    ridge_color = lerp((0.118, 0.294, 0.231), (0.333, 0.651, 0.188), day_blend)
    grass_color = lerp((0.114, 0.302, 0.227), (0.416, 0.690, 0.298), day_blend)

    near_hill = front_hill_y(x)
    artists.append(ax.fill_between(x, 0, near_hill, facecolor=near_color, zorder=5))
    artists.extend(ax.plot(x, near_hill, color=ridge_color, linewidth=1.5, alpha=0.85, zorder=5.1))

    for gx, bh, lean in grass_blades:
        gy = front_hill_y(gx) - 0.03
        artists.extend(ax.plot(
            [gx, gx + lean], [gy, gy + bh],
            color=grass_color, linewidth=1.2, alpha=0.85, zorder=5.2,
        ))

    return artists


def draw_home_garden(ax, day_blend=1.0):
    """Draw picket fence and flowers beside Home in Zone 1."""
    artists = []
    fence_color = lerp((0.46, 0.45, 0.48), (0.96, 0.94, 0.90), day_blend)
    post_y = front_hill_y(6.5) - 0.02

    artists.append(ax.add_patch(patches.Rectangle(
        (5.55, post_y + 0.12), 2.10, 0.045,
        facecolor=fence_color, edgecolor='#4A4E69', linewidth=0.5, zorder=5.5,
    )))
    artists.append(ax.add_patch(patches.Rectangle(
        (5.55, post_y + 0.28), 2.10, 0.045,
        facecolor=fence_color, edgecolor='#4A4E69', linewidth=0.5, zorder=5.5,
    )))
    for fx in np.linspace(5.65, 7.55, 8):
        fy = front_hill_y(fx) - 0.02
        artists.append(ax.add_patch(patches.Polygon(
            [
                (fx - 0.04, fy),
                (fx + 0.04, fy),
                (fx + 0.04, fy + 0.36),
                (fx, fy + 0.43),
                (fx - 0.04, fy + 0.36),
            ],
            closed=True,
            facecolor=fence_color, edgecolor='#4A4E69', linewidth=0.5, zorder=5.6,
        )))

    for flx, fcolor in [(2.8, '#FF6B9D'), (3.15, '#FFD166'), (6.2, '#FF6B9D'), (6.8, '#FFD166'), (7.3, '#A78BFA')]:
        fly = front_hill_y(flx) - 0.01
        artists.extend(ax.plot([flx, flx], [fly, fly + 0.14], color='#2D6A4F', linewidth=1.3, zorder=5.7))
        artists.append(ax.add_patch(patches.Circle(
            (flx, fly + 0.16), 0.045, facecolor=fcolor, edgecolor='none', zorder=5.8,
        )))
        artists.append(ax.add_patch(patches.Circle(
            (flx, fly + 0.16), 0.016, facecolor='#FFF3B0', edgecolor='none', zorder=5.85,
        )))

    return artists


def draw_playground(ax, day_blend=1.0):
    """Draw the Playground (sign, swing set frame, bench, slide) in Zone 2 (x=20.5..28.2)."""
    artists = []
    wood_color = lerp((0.28, 0.18, 0.12), (0.54, 0.36, 0.22), day_blend)
    frame_red = lerp((0.45, 0.16, 0.18), (0.86, 0.27, 0.31), day_blend)
    slide_yellow = lerp((0.55, 0.46, 0.20), (0.98, 0.78, 0.22), day_blend)
    teal_accent = lerp((0.15, 0.38, 0.42), (0.18, 0.68, 0.65), day_blend)

    sign_x = 20.6
    sy = front_hill_y(sign_x) - 0.02
    artists.append(ax.add_patch(patches.Rectangle(
        (sign_x - 0.03, sy), 0.06, 0.85, facecolor=wood_color, edgecolor='none', zorder=5.6,
    )))
    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (sign_x - 0.56, sy + 0.68), 1.12, 0.26,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='#FFF3D6', edgecolor='#3D2B1F', linewidth=0.9, zorder=5.7,
    )))
    artists.append(ax.text(
        sign_x, sy + 0.81, "PLAYGROUND",
        ha='center', va='center', fontsize=6.5, fontweight='bold', color='#2B1D12', zorder=5.8,
    ))

    # Swing set A-frame (seats are drawn dynamically so an NPC child can swing!)
    sw_left, sw_right = 22.0, 23.8
    sw_top_y = 2.55
    sw_l_base = front_hill_y(sw_left) - 0.02
    sw_r_base = front_hill_y(sw_right) - 0.02

    artists.extend(ax.plot([sw_left - 0.28, sw_left + 0.10], [sw_l_base, sw_top_y], color=frame_red, linewidth=3.2, solid_capstyle='round', zorder=5.5))
    artists.extend(ax.plot([sw_left + 0.36, sw_left + 0.10], [sw_l_base, sw_top_y], color=frame_red, linewidth=3.2, solid_capstyle='round', zorder=5.5))
    artists.extend(ax.plot([sw_right - 0.36, sw_right - 0.10], [sw_r_base, sw_top_y], color=frame_red, linewidth=3.2, solid_capstyle='round', zorder=5.5))
    artists.extend(ax.plot([sw_right + 0.28, sw_right - 0.10], [sw_r_base, sw_top_y], color=frame_red, linewidth=3.2, solid_capstyle='round', zorder=5.5))
    artists.extend(ax.plot([sw_left + 0.06, sw_right - 0.06], [sw_top_y, sw_top_y], color=frame_red, linewidth=3.8, solid_capstyle='round', zorder=5.6))

    # Empty right swing seat
    sx_idle = 23.25
    seat_y = 1.48
    artists.extend(ax.plot([sx_idle - 0.11, sx_idle - 0.11], [sw_top_y, seat_y], color='#CBD5E1', linewidth=1.1, zorder=5.4))
    artists.extend(ax.plot([sx_idle + 0.11, sx_idle + 0.11], [sw_top_y, seat_y], color='#CBD5E1', linewidth=1.1, zorder=5.4))
    artists.append(ax.add_patch(patches.Rectangle(
        (sx_idle - 0.15, seat_y - 0.03), 0.30, 0.06,
        facecolor=wood_color, edgecolor='#1E140E', linewidth=0.7, zorder=5.5,
    )))

    # Park bench
    bx = 24.75
    by = front_hill_y(bx) - 0.02
    for leg_x in [bx - 0.34, bx + 0.34]:
        artists.append(ax.add_patch(patches.Rectangle(
            (leg_x - 0.03, by), 0.06, 0.36, facecolor='#334155', edgecolor='none', zorder=5.4,
        )))
    artists.append(ax.add_patch(patches.Rectangle(
        (bx - 0.44, by + 0.22), 0.88, 0.07, facecolor=wood_color, edgecolor='#1E140E', linewidth=0.6, zorder=5.5,
    )))
    artists.append(ax.add_patch(patches.Rectangle(
        (bx - 0.44, by + 0.36), 0.88, 0.11, facecolor=wood_color, edgecolor='#1E140E', linewidth=0.6, zorder=5.5,
    )))

    # Slide
    sl_x0 = 26.2
    sl_top_y = 2.35
    sl_base = front_hill_y(sl_x0) - 0.02
    artists.extend(ax.plot([sl_x0, sl_x0 + 0.16], [sl_base, sl_top_y], color=teal_accent, linewidth=3.0, solid_capstyle='round', zorder=5.5))
    artists.extend(ax.plot([sl_x0 + 0.32, sl_x0 + 0.32], [sl_base, sl_top_y], color=teal_accent, linewidth=3.0, solid_capstyle='round', zorder=5.5))
    for rung_u in np.linspace(0.2, 0.85, 5):
        ry = lerp(sl_base, sl_top_y, rung_u)
        rx_l = lerp(sl_x0, sl_x0 + 0.16, rung_u)
        artists.extend(ax.plot([rx_l, sl_x0 + 0.32], [ry, ry], color='#F4F1DE', linewidth=1.6, zorder=5.55))
    artists.append(ax.add_patch(patches.Rectangle(
        (sl_x0 + 0.14, sl_top_y - 0.04), 0.36, 0.08, facecolor=teal_accent, edgecolor='#133C55', linewidth=0.7, zorder=5.6,
    )))
    s = np.linspace(0, 1, 24)
    chute_x = (sl_x0 + 0.48) + 1.45 * s
    chute_y = sl_top_y - (sl_top_y - (front_hill_y(sl_x0 + 1.93) + 0.05)) * (s ** 1.35)
    artists.extend(ax.plot(chute_x, chute_y, color=slide_yellow, linewidth=5.5, solid_capstyle='round', zorder=5.65))
    artists.extend(ax.plot(chute_x, chute_y + 0.04, color='#FFF3B0', linewidth=1.4, solid_capstyle='round', zorder=5.7))

    return artists


def draw_train_track_and_station(ax, day_blend=1.0, rain=0.0):
    """Draw the railway track spanning behind Home and Playground, the TRAIN stop, and the RIGHT-side tunnel."""
    artists = []

    ballast_color = lerp((0.16, 0.17, 0.23), (0.46, 0.47, 0.51), day_blend)
    tie_color = lerp((0.18, 0.11, 0.08), (0.36, 0.24, 0.16), day_blend)
    rail_color = lerp((0.55, 0.60, 0.68), (0.78, 0.82, 0.88), day_blend)
    wood_color = lerp((0.24, 0.15, 0.10), (0.50, 0.33, 0.21), day_blend)
    roof_color = lerp((0.18, 0.22, 0.30), (0.62, 0.23, 0.23), day_blend)
    stone_color = lerp((0.22, 0.24, 0.29), (0.52, 0.54, 0.58), day_blend)

    track_start = -2.0
    track_end = tunnel_x + 1.5

    # Continuous ballast, sleepers, and steel rails spanning behind Home, Playground, and Station
    artists.append(ax.add_patch(patches.Rectangle(
        (track_start, track_y - 0.18),
        track_end - track_start,
        0.22,
        facecolor=ballast_color,
        edgecolor='none',
        zorder=3.6,
    )))

    for tx in np.arange(track_start + 0.1, track_end, 0.28):
        artists.append(ax.add_patch(patches.Polygon(
            [
                (tx - 0.06, track_y - 0.02),
                (tx + 0.06, track_y - 0.02),
                (tx + 0.08, track_y + 0.05),
                (tx - 0.04, track_y + 0.05),
            ],
            closed=True,
            facecolor=tie_color,
            edgecolor='none',
            zorder=3.7,
        )))

    artists.extend(ax.plot([track_start, track_end], [track_y + 0.01, track_y + 0.01], color=rail_color, linewidth=1.8, zorder=3.8))
    artists.extend(ax.plot([track_start, track_end], [track_y + 0.05, track_y + 0.05], color=rail_color, linewidth=2.2, zorder=3.8))

    # Home-side wooden boarding platform (just right of Home)
    artists.append(ax.add_patch(patches.Rectangle(
        (home_stop_x - 0.55, track_y - 0.04),
        1.10,
        0.08,
        facecolor=wood_color,
        edgecolor='#1E140E',
        linewidth=0.6,
        zorder=3.9,
    )))

    # Train Stop Shelter in Zone 3 (at play_stop_x = 37.5)
    plat_left = play_stop_x - 0.85
    plat_w = 1.70
    artists.append(ax.add_patch(patches.Rectangle(
        (plat_left, track_y - 0.04),
        plat_w,
        0.09,
        facecolor=wood_color,
        edgecolor='#1E140E',
        linewidth=0.7,
        zorder=3.9,
    )))

    for px in [plat_left + 0.18, plat_left + plat_w - 0.24]:
        artists.append(ax.add_patch(patches.Rectangle(
            (px, track_y + 0.04),
            0.07,
            1.42,
            facecolor=wood_color,
            edgecolor='#1E140E',
            linewidth=0.6,
            zorder=3.85,
        )))

    artists.append(ax.add_patch(patches.Polygon(
        [
            (plat_left - 0.05, track_y + 1.44),
            (plat_left + plat_w * 0.5, track_y + 1.72),
            (plat_left + plat_w + 0.05, track_y + 1.44),
        ],
        closed=True,
        facecolor=roof_color,
        edgecolor='#1B1B22',
        linewidth=0.8,
        zorder=4.9,
    )))

    sign_x = plat_left - 0.24
    artists.append(ax.add_patch(patches.Rectangle(
        (sign_x - 0.025, track_y - 0.02),
        0.05,
        0.92,
        facecolor=wood_color,
        edgecolor='none',
        zorder=3.9,
    )))
    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (sign_x - 0.28, track_y + 0.72),
        0.56,
        0.22,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor='#F4E8C1',
        edgecolor='#3D2B1F',
        linewidth=0.8,
        zorder=3.95,
    )))
    artists.append(ax.text(
        sign_x,
        track_y + 0.83,
        "TRAIN",
        ha='center',
        va='center',
        fontsize=6.5,
        fontweight='bold',
        color='#2B1D12',
        zorder=4.0,
    ))

    lamp_x = play_stop_x
    lamp_y = track_y + 1.35
    artists.extend(ax.plot([lamp_x, lamp_x], [track_y + 1.44, lamp_y + 0.04], color='#222', linewidth=1.2, zorder=4.85))
    glow_alpha = 0.22 + 0.18 * (1.0 - day_blend) + 0.12 * rain
    artists.append(ax.add_patch(patches.Circle(
        (lamp_x, lamp_y), 0.26, facecolor='#FFD166', edgecolor='none', alpha=glow_alpha * 0.45, zorder=4.82,
    )))
    artists.append(ax.add_patch(patches.Circle(
        (lamp_x, lamp_y), 0.055, facecolor='#FFF3B0', edgecolor='#D49B27', linewidth=0.7, zorder=4.88,
    )))

    # Stone railway tunnel arch at the RIGHT side (train emerges out of the dark opening!)
    tunnel_hill_x = np.linspace(tunnel_x - 0.35, tunnel_x + 2.35, 60)
    tunnel_hill_y = track_y + 1.95 * np.maximum(0.0, np.sin(np.pi * (tunnel_hill_x - (tunnel_x - 0.35)) / 2.70)) ** 0.65
    hill_mound_color = lerp((0.067, 0.176, 0.141), (0.169, 0.576, 0.282), day_blend)
    artists.append(ax.fill_between(
        tunnel_hill_x, track_y - 0.18, tunnel_hill_y,
        facecolor=hill_mound_color, edgecolor='#1E4B3B', linewidth=1.0, zorder=4.0,
    ))
    # Dark tunnel interior behind the train
    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (tunnel_x + 0.12, track_y - 0.04),
        1.20,
        1.22,
        boxstyle="round,pad=0.01,rounding_size=0.32",
        facecolor='#090C14',
        edgecolor='none',
        zorder=4.05,
    )))
    # Hollow stone portal arch frame in front of the emerging train
    arch_theta = np.linspace(0, np.pi, 24)
    inner_pts = list(zip(tunnel_x + 0.72 - 0.52 * np.cos(arch_theta), track_y + 0.72 + 0.44 * np.sin(arch_theta)))
    arch_poly = [
        (tunnel_x, track_y - 0.06),
        (tunnel_x, track_y + 1.38),
        (tunnel_x + 1.44, track_y + 1.38),
        (tunnel_x + 1.44, track_y - 0.06),
        (tunnel_x + 1.24, track_y - 0.06),
        (tunnel_x + 1.24, track_y + 0.72),
    ] + list(reversed(inner_pts)) + [
        (tunnel_x + 0.20, track_y + 0.72),
        (tunnel_x + 0.20, track_y - 0.06),
    ]
    artists.append(ax.add_patch(patches.Polygon(
        arch_poly,
        closed=True,
        facecolor=stone_color,
        edgecolor='#1E222B',
        linewidth=1.1,
        zorder=4.82,
    )))

    return artists


def draw_home_cottage(ax, t, at_home=True, door_open=False, day_blend=1.0):
    """Draw the cozy home cottage in Zone 1 in front of the background railway track."""
    artists = []
    base_y = front_hill_y(home_x) - 0.06
    house_w = 1.65
    house_h = 1.18
    left_x = home_x - house_w / 2.0

    wall_color = lerp((0.42, 0.37, 0.34), (0.97, 0.92, 0.80), day_blend)
    trim_color = lerp((0.25, 0.20, 0.18), (0.82, 0.69, 0.52), day_blend)
    roof_color = lerp((0.42, 0.16, 0.16), (0.78, 0.28, 0.24), day_blend)
    door_color = lerp((0.24, 0.14, 0.08), (0.48, 0.28, 0.14), day_blend)
    win_bg = lerp((1.0, 0.89, 0.56), (1.0, 0.95, 0.78), day_blend)

    chim_x = left_x + 0.24
    chim_top = base_y + house_h + 0.56
    artists.append(ax.add_patch(patches.Rectangle(
        (chim_x, base_y + house_h + 0.08),
        0.18,
        0.48,
        facecolor=lerp((0.30, 0.18, 0.16), (0.58, 0.31, 0.26), day_blend),
        edgecolor='#2B1B17',
        linewidth=0.8,
        zorder=8.0,
    )))
    for i in range(4):
        age = ((t * 0.03 + i / 4.0) % 1.0)
        sx = chim_x + 0.09 + 0.14 * np.sin(0.1 * t + i) + 0.18 * age
        sy = chim_top + 0.08 + 0.60 * age
        sr = 0.06 + 0.09 * age
        artists.append(ax.add_patch(patches.Circle(
            (sx, sy), sr,
            facecolor='#E2E8F0', edgecolor='none',
            alpha=0.45 * (1.0 - age), zorder=7.9,
        )))

    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (left_x, base_y),
        house_w,
        house_h,
        boxstyle="round,pad=0.01,rounding_size=0.04",
        facecolor=wall_color,
        edgecolor='#2D241E',
        linewidth=1.1,
        zorder=8.1,
    )))

    artists.append(ax.add_patch(patches.Polygon(
        [
            (left_x - 0.18, base_y + house_h - 0.02),
            (home_x, base_y + house_h + 0.68),
            (left_x + house_w + 0.18, base_y + house_h - 0.02),
        ],
        closed=True,
        facecolor=roof_color,
        edgecolor='#2D1614',
        linewidth=1.1,
        zorder=8.5,
    )))

    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (home_x - 0.24, base_y + house_h + 0.08),
        0.48,
        0.18,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor='#FFF8E7',
        edgecolor='#3D2B1F',
        linewidth=0.7,
        zorder=8.6,
    )))
    artists.append(ax.text(
        home_x,
        base_y + house_h + 0.17,
        "HOME",
        ha='center',
        va='center',
        fontsize=6.2,
        fontweight='bold',
        color='#3D2B1F',
        zorder=8.65,
    ))

    door_w, door_h = 0.34, 0.72
    door_left = left_x + house_w - 0.46
    if door_open:
        artists.append(ax.add_patch(patches.Rectangle(
            (door_left, base_y + 0.02),
            door_w,
            door_h,
            facecolor='#FFE8A3',
            edgecolor='#2D241E',
            linewidth=0.9,
            zorder=8.2,
        )))
        artists.append(ax.add_patch(patches.Rectangle(
            (door_left - 0.12, base_y + 0.02),
            0.12,
            door_h,
            facecolor=door_color,
            edgecolor='#2D241E',
            linewidth=0.8,
            zorder=8.3,
        )))
    else:
        artists.append(ax.add_patch(patches.Rectangle(
            (door_left, base_y + 0.02),
            door_w,
            door_h,
            facecolor=door_color,
            edgecolor='#2D241E',
            linewidth=0.9,
            zorder=8.25,
        )))
        artists.append(ax.add_patch(patches.Circle(
            (door_left + 0.07, base_y + 0.35),
            0.025,
            facecolor='#FFD166',
            edgecolor='none',
            zorder=8.3,
        )))

    win_x = left_x + 0.18
    win_y = base_y + 0.34
    win_w, win_h = 0.84, 0.56
    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (win_x, win_y),
        win_w,
        win_h,
        boxstyle="round,pad=0.01,rounding_size=0.04",
        facecolor=win_bg,
        edgecolor=trim_color,
        linewidth=2.0,
        zorder=8.25,
    )))

    # When at home, both children smile inside the window with EACH having their own balloon!
    if at_home:
        specs = [
            (win_x + 0.23, '#F7D1B5', '#4A2C2A', '#3A86FF', False, '#FF476F', -0.10),
            (win_x + 0.58, '#F1C29B', '#2B1B17', '#FF9F1C', True, '#FFB703', 0.10),
        ]
        for cx_w, skin, hair, shirt, has_pony, bal_col, bal_dx in specs:
            cy_h = win_y + 0.31
            artists.append(ax.add_patch(patches.Ellipse(
                (cx_w, win_y + 0.13), 0.24, 0.18,
                facecolor=shirt, edgecolor='none', zorder=8.32,
            )))
            artists.append(ax.add_patch(patches.Circle(
                (cx_w, cy_h), 0.105,
                facecolor=skin, edgecolor='#C69C72', linewidth=0.6, zorder=8.34,
            )))
            artists.append(ax.add_patch(patches.Ellipse(
                (cx_w, cy_h + 0.075), 0.21, 0.095,
                facecolor=hair, edgecolor='none', zorder=8.38,
            )))
            if has_pony:
                artists.append(ax.add_patch(patches.Circle(
                    (cx_w + 0.09, cy_h + 0.075), 0.024,
                    facecolor='#FF476F', edgecolor='none', zorder=8.39,
                )))
            for ex in (cx_w - 0.032, cx_w + 0.032):
                artists.append(ax.add_patch(patches.Circle(
                    (ex, cy_h + 0.015), 0.013, facecolor='#1E1E24', zorder=8.40,
                )))
            artists.append(ax.add_patch(patches.Arc(
                (cx_w, cy_h - 0.025), 0.07, 0.05,
                theta1=200, theta2=340, color='#5C372A', linewidth=1.1, zorder=8.40,
            )))

            bx = cx_w + bal_dx
            by = win_y + 0.44 + 0.02 * np.sin(0.1 * t + bal_dx * 5)
            artists.extend(ax.plot(
                [cx_w + 0.04 * np.sign(bal_dx), bx], [win_y + 0.14, by - 0.09],
                color='#D49B27', linewidth=0.9, zorder=8.41,
            ))
            artists.append(ax.add_patch(patches.Ellipse(
                (bx, by), 0.14, 0.18, angle=-bal_dx * 60,
                facecolor=bal_col, edgecolor='#333333', linewidth=0.6, zorder=8.42,
            )))

    artists.extend(ax.plot(
        [win_x - 0.04, win_x + win_w + 0.04],
        [win_y - 0.01, win_y - 0.01],
        color=trim_color, linewidth=3.2, solid_capstyle='round', zorder=8.45,
    ))

    artists.append(ax.add_patch(patches.Rectangle(
        (door_left - 0.05, base_y - 0.04),
        door_w + 0.10,
        0.07,
        facecolor=lerp((0.35, 0.35, 0.38), (0.68, 0.68, 0.70), day_blend),
        edgecolor='#2D241E',
        linewidth=0.6,
        zorder=8.2,
    )))

    return artists


def draw_stars_and_clouds(ax, t, cam_x=0.0, day_blend=1.0, rain=0.0):
    """Draw twinkling stars and clouds relative to the current camera frame."""
    artists = []
    night_vis = max(0.0, 1.0 - day_blend * 1.4) * (1.0 - 0.75 * rain)

    if night_vis > 0.02:
        for sx_rel, sy, brightness in stars:
            sx = cam_x + sx_rel
            twinkle = np.clip(brightness * (0.72 + 0.28 * np.sin(0.22 * t + sx_rel * 1.7)), 0.15, 1.0)
            alpha = twinkle * night_vis
            artists.append(ax.add_patch(patches.Circle(
                (sx, sy),
                0.026 * brightness,
                facecolor=(1.0, 0.98, 0.88),
                edgecolor='none',
                alpha=alpha,
                zorder=1.5,
            )))
            if brightness >= 0.9:
                arm = 0.075 + 0.025 * np.sin(0.25 * t + sx_rel)
                artists.extend(ax.plot(
                    [sx - arm, sx + arm], [sy, sy],
                    color=(1.0, 0.98, 0.9), linewidth=0.8, alpha=0.45 * alpha, zorder=1.5,
                ))
                artists.extend(ax.plot(
                    [sx, sx], [sy - arm, sy + arm],
                    color=(1.0, 0.98, 0.9), linewidth=0.8, alpha=0.45 * alpha, zorder=1.5,
                ))

    cloud_color = lerp((0.137, 0.224, 0.357), (0.98, 0.99, 1.0), day_blend)
    storm_cloud_color = lerp((0.10, 0.13, 0.20), (0.34, 0.40, 0.49), day_blend)
    cloud_color = lerp(cloud_color, storm_cloud_color, rain)
    cloud_alpha = lerp(lerp(0.35, 0.82, day_blend), 0.92, rain)

    cloud_specs = [
        (cam_x + ((2.2 + 0.014 * t) % (view_width + 3) - 1.5), 4.45, 1.05),
        (cam_x + ((7.8 + 0.010 * t) % (view_width + 3) - 1.5), 4.90, 0.90),
    ]
    if rain > 0.05:
        cloud_specs.extend([
            (cam_x + ((4.8 + 0.018 * t) % (view_width + 3) - 1.5), 4.75, 1.25),
            (cam_x + ((9.9 + 0.015 * t) % (view_width + 3) - 1.5), 4.50, 1.10),
        ])

    for idx, (cx, cy, sc) in enumerate(cloud_specs):
        c_alpha = cloud_alpha * (rain if idx >= 2 else 1.0)
        if c_alpha <= 0.02:
            continue
        for dx, dy, rx, ry in [
            (0.0, 0.0, 0.68, 0.20),
            (-0.40, -0.04, 0.44, 0.15),
            (0.44, -0.03, 0.48, 0.16),
        ]:
            artists.append(ax.add_patch(patches.Ellipse(
                (cx + dx * sc, cy + dy * sc),
                rx * 2 * sc,
                ry * 2 * sc,
                facecolor=cloud_color,
                edgecolor='none',
                alpha=c_alpha,
                zorder=1.8,
            )))

    return artists


def draw_celestial_body(ax, t, cam_x=0.0, day_blend=1.0, rain=0.0):
    """Draw the clickable sun (day) and moon (night)."""
    artists = []
    cx, cy = celestial_center(t, cam_x)
    haze = 1.0 - 0.35 * rain

    moon_alpha = max(0.0, 1.0 - day_blend) * haze
    if moon_alpha > 0.01:
        for radius, alpha in [(1.25, 0.035), (1.05, 0.045), (0.88, 0.065), (0.72, 0.095), (0.58, 0.16)]:
            artists.append(ax.add_patch(patches.Circle(
                (cx, cy), radius,
                facecolor='#90B4E8', edgecolor='none',
                alpha=alpha * moon_alpha, zorder=1.9,
            )))

        artists.append(ax.add_patch(patches.Circle(
            (cx, cy), 0.48,
            facecolor='#F6F1D1', edgecolor='#DDD6AE',
            linewidth=1.0, alpha=moon_alpha, zorder=2.1,
        )))

        craters = [
            (cx - 0.16, cy + 0.12, 0.085),
            (cx + 0.12, cy - 0.06, 0.065),
            (cx + 0.19, cy + 0.16, 0.05),
            (cx - 0.08, cy - 0.20, 0.07),
        ]
        for crx, cry, crr in craters:
            artists.append(ax.add_patch(patches.Circle(
                (crx, cry), crr,
                facecolor='#E4DDB7', edgecolor='#CFC79E',
                linewidth=0.5, alpha=moon_alpha, zorder=2.2,
            )))

    if day_blend > 0.01:
        sun_alpha = day_blend * haze
        for radius, alpha in [(1.35, 0.05), (1.08, 0.08), (0.85, 0.13), (0.66, 0.22)]:
            artists.append(ax.add_patch(patches.Circle(
                (cx, cy), radius,
                facecolor='#FFD166', edgecolor='none',
                alpha=alpha * sun_alpha, zorder=1.9,
            )))

        num_rays = 12
        base_angle = 0.025 * t
        for i in range(num_rays):
            ang = base_angle + i * (2 * np.pi / num_rays)
            r_in = 0.56
            r_out = 0.78 + 0.05 * np.sin(0.2 * t + i)
            artists.extend(ax.plot(
                [cx + r_in * np.cos(ang), cx + r_out * np.cos(ang)],
                [cy + r_in * np.sin(ang), cy + r_out * np.sin(ang)],
                color='#FFE066',
                linewidth=2.2,
                solid_capstyle='round',
                alpha=0.85 * sun_alpha,
                zorder=2.0,
            ))

        artists.append(ax.add_patch(patches.Circle(
            (cx, cy), 0.49,
            facecolor='#FFD93D', edgecolor='#FFB703',
            linewidth=1.2, alpha=sun_alpha, zorder=2.1,
        )))
        artists.append(ax.add_patch(patches.Circle(
            (cx - 0.08, cy + 0.08), 0.30,
            facecolor='#FFF3B0', edgecolor='none',
            alpha=0.5 * sun_alpha, zorder=2.2,
        )))

    return artists


def draw_wildlife_and_creatures(ax, t, cam_x=0.0, day_blend=1.0, rain=0.0):
    """Draw flying birds, hopping songbirds, hopping bunny, grazing sheep, fireflies, and butterflies."""
    artists = []
    calm = max(0.0, 1.0 - rain)

    # Flying birds across the sky (visible in calm daylight)
    bird_vis = max(0.0, (day_blend - 0.2) / 0.8) * calm
    if bird_vis > 0.05:
        for bx0, by0, bscale, bphase, bcolor in [
            (2.4, 4.9, 1.0, 0.0, '#1D3557'),
            (3.1, 5.15, 0.85, 1.1, '#1D3557'),
            (6.8, 4.55, 0.95, 2.2, '#2B2D42'),
            (9.4, 5.05, 0.8, 0.7, '#1D3557'),
        ]:
            bx = cam_x + ((bx0 + 0.025 * t) % (view_width + 2.0) - 1.0)
            flap = 0.05 * np.sin(0.35 * t + bphase) * bscale
            span = 0.14 * bscale
            artists.extend(ax.plot(
                [bx - span, bx - span * 0.45, bx, bx + span * 0.45, bx + span],
                [by0 + flap, by0 + 0.038 * bscale + flap * 0.4, by0, by0 + 0.038 * bscale + flap * 0.4, by0 + flap],
                color=bcolor, linewidth=1.4 * bscale, alpha=0.8 * bird_vis, zorder=2.0,
            ))

    # Cute hopping songbirds in the meadow / playground
    if calm > 0.1:
        for sb_x0, sb_amp, sb_phase, sb_col in [
            (8.6, 0.45, 0.0, '#E76F51'),
            (24.8, 0.55, 1.5, '#3A86FF'),
        ]:
            sb_x = sb_x0 + sb_amp * np.sin(0.06 * t + sb_phase)
            hop = 0.05 * abs(np.sin(0.24 * t + sb_phase))
            sb_y = front_hill_y(sb_x) + 0.03 + hop
            dir_s = 1 if np.cos(0.06 * t + sb_phase) >= 0 else -1
            artists.append(ax.add_patch(patches.Ellipse(
                (sb_x, sb_y), 0.12, 0.08, facecolor=sb_col, edgecolor='#222', linewidth=0.5, alpha=calm, zorder=6.3,
            )))
            artists.append(ax.add_patch(patches.Circle(
                (sb_x + dir_s * 0.055, sb_y + 0.03), 0.038, facecolor=sb_col, edgecolor='#222', linewidth=0.5, alpha=calm, zorder=6.32,
            )))
            artists.append(ax.add_patch(patches.Polygon(
                [(sb_x + dir_s * 0.09, sb_y + 0.03), (sb_x + dir_s * 0.13, sb_y + 0.025), (sb_x + dir_s * 0.09, sb_y + 0.015)],
                closed=True, facecolor='#FFB703', edgecolor='none', alpha=calm, zorder=6.33,
            )))

    # Hopping Bunny in the countryside meadow (x ~ 13.5..16.2)
    bun_x = 14.8 + 1.15 * np.sin(0.045 * t)
    bun_dir = 1 if np.cos(0.045 * t) >= 0 else -1
    bun_hop = 0.08 * abs(np.sin(0.20 * t))
    bun_y = front_hill_y(bun_x) + 0.06 + bun_hop
    bun_col = lerp((0.68, 0.65, 0.62), (0.95, 0.92, 0.88), day_blend)
    artists.append(ax.add_patch(patches.Ellipse(
        (bun_x, bun_y), 0.26, 0.17, facecolor=bun_col, edgecolor='#4A4E69', linewidth=0.6, zorder=6.2,
    )))
    artists.append(ax.add_patch(patches.Circle(
        (bun_x - bun_dir * 0.14, bun_y + 0.01), 0.045, facecolor='#FFFFFF', edgecolor='#CBD5E1', linewidth=0.4, zorder=6.15,
    )))
    artists.append(ax.add_patch(patches.Circle(
        (bun_x + bun_dir * 0.12, bun_y + 0.08), 0.085, facecolor=bun_col, edgecolor='#4A4E69', linewidth=0.6, zorder=6.25,
    )))
    for ear_dx in (-0.02, 0.02):
        artists.append(ax.add_patch(patches.Ellipse(
            (bun_x + bun_dir * 0.10 + ear_dx, bun_y + 0.21), 0.04, 0.14, angle=-bun_dir * 12,
            facecolor=bun_col, edgecolor='#4A4E69', linewidth=0.5, zorder=6.22,
        )))
    artists.append(ax.add_patch(patches.Circle(
        (bun_x + bun_dir * 0.15, bun_y + 0.09), 0.014, facecolor='#1E1E24', zorder=6.28,
    )))

    # Gentle Grazing Sheep in the countryside / near playground (x ~ 11.2 and x ~ 29.0)
    for sh_x0, sh_amp, sh_phase in [(11.2, 0.35, 0.0), (29.0, 0.30, 1.4)]:
        sh_x = sh_x0 + sh_amp * np.sin(0.025 * t + sh_phase)
        sh_dir = 1 if np.cos(0.025 * t + sh_phase) >= 0 else -1
        sh_y = front_hill_y(sh_x) + 0.14
        wool_col = lerp((0.68, 0.68, 0.72), (0.98, 0.97, 0.94), day_blend)
        # Legs
        for lx in (-0.12, -0.04, 0.06, 0.13):
            artists.extend(ax.plot([sh_x + lx, sh_x + lx], [sh_y - 0.15, sh_y - 0.03], color='#2B2D42', linewidth=2.0, zorder=6.1))
        # Fluffy wool body
        for wx, wy, wr in [(-0.10, 0.0, 0.11), (0.0, 0.03, 0.13), (0.10, 0.0, 0.11), (0.0, -0.02, 0.11)]:
            artists.append(ax.add_patch(patches.Circle(
                (sh_x + wx, sh_y + wy), wr, facecolor=wool_col, edgecolor='none', zorder=6.15,
            )))
        # Sheep head dipping slightly to graze
        graze_dip = -0.05 * max(0.0, np.sin(0.07 * t + sh_phase))
        artists.append(ax.add_patch(patches.Ellipse(
            (sh_x + sh_dir * 0.21, sh_y + 0.02 + graze_dip), 0.14, 0.11,
            facecolor='#2B2D42', edgecolor='#1A1B26', linewidth=0.5, zorder=6.2,
        )))
        artists.append(ax.add_patch(patches.Circle(
            (sh_x + sh_dir * 0.24, sh_y + 0.035 + graze_dip), 0.013, facecolor='white', zorder=6.25,
        )))

    # Fireflies (night) and Butterflies (calm day)
    if calm > 0.02:
        if day_blend < 0.98:
            firefly_fade = (1.0 - day_blend) * calm
            for fx0, fy0, phase in fireflies:
                fx = fx0 + 0.22 * np.sin(0.11 * t + phase)
                fy = fy0 + 0.14 * np.cos(0.15 * t + phase * 1.3)
                pulse = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(0.28 * t + phase))
                artists.append(ax.add_patch(patches.Circle(
                    (fx, fy), 0.055, facecolor='#FFE066', edgecolor='none',
                    alpha=0.22 * pulse * firefly_fade, zorder=6.0,
                )))
                artists.append(ax.add_patch(patches.Circle(
                    (fx, fy), 0.02, facecolor='#FFF3B0', edgecolor='none',
                    alpha=0.9 * pulse * firefly_fade, zorder=6.1,
                )))

        if day_blend > 0.05:
            bf_fade = day_blend * calm
            for bx0, by0, phase, bcolor in butterflies:
                bx = bx0 + 0.30 * np.sin(0.09 * t + phase)
                by = by0 + 0.16 * np.sin(0.18 * t + phase * 1.4)
                wing_w = 0.03 + 0.05 * abs(np.sin(0.45 * t + phase))
                for side in (-1, 1):
                    artists.append(ax.add_patch(patches.Ellipse(
                        (bx + side * wing_w * 0.55, by + 0.01),
                        wing_w, 0.06, angle=side * 22,
                        facecolor=bcolor, edgecolor='none',
                        alpha=0.9 * bf_fade, zorder=6.2,
                    )))

    return artists


def draw_playground_npcs(ax, t, rain=0.0):
    """Draw other children moving around and playing in the Playground (Zone 2)."""
    artists = []
    # When raining heavily, NPC children thin out / run toward shelter
    npc_alpha = max(0.25, 1.0 - 0.65 * rain)

    # 1) Child swinging on the left swing (pivot at x=22.55, y=2.55)
    piv_x, piv_y = 22.55, 2.55
    rope_len = 1.07
    sw_ang = 0.52 * np.sin(0.13 * t)
    seat_x = piv_x + rope_len * np.sin(sw_ang)
    seat_y = piv_y - rope_len * np.cos(sw_ang)
    for dx in (-0.10, 0.10):
        artists.extend(ax.plot(
            [piv_x + dx, seat_x + dx], [piv_y, seat_y],
            color='#CBD5E1', linewidth=1.1, alpha=npc_alpha, zorder=5.45,
        ))
    artists.append(ax.add_patch(patches.Rectangle(
        (seat_x - 0.14, seat_y - 0.025), 0.28, 0.055,
        facecolor='#6F4518', edgecolor='#1E140E', linewidth=0.6, alpha=npc_alpha, zorder=5.5,
    )))
    # Swinging child body
    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (seat_x - 0.09, seat_y + 0.03), 0.18, 0.26,
        boxstyle="round,pad=0.01,rounding_size=0.05",
        facecolor='#2EC4B6', edgecolor='#1D2D44', linewidth=0.7, alpha=npc_alpha, zorder=5.6,
    )))
    artists.append(ax.add_patch(patches.Circle(
        (seat_x, seat_y + 0.39), 0.11,
        facecolor='#E8B892', edgecolor='#A47551', linewidth=0.6, alpha=npc_alpha, zorder=5.65,
    )))
    artists.append(ax.add_patch(patches.Ellipse(
        (seat_x, seat_y + 0.46), 0.22, 0.10,
        facecolor='#3D2B1F', edgecolor='none', alpha=npc_alpha, zorder=5.68,
    )))
    for ex in (seat_x - 0.032, seat_x + 0.032):
        artists.append(ax.add_patch(patches.Circle(
            (ex, seat_y + 0.40), 0.013, facecolor='#1E1E24', alpha=npc_alpha, zorder=5.70,
        )))
    artists.append(ax.add_patch(patches.Arc(
        (seat_x, seat_y + 0.365), 0.065, 0.045,
        theta1=200, theta2=340, color='#5C372A', linewidth=1.0, alpha=npc_alpha, zorder=5.70,
    )))

    # 2) Child sliding down the yellow slide repetitively (x=26.7 -> 28.1)
    sl_cycle = (0.028 * t) % 1.0
    if sl_cycle < 0.72:
        u = sl_cycle / 0.72
        sl_x = 26.68 + 1.42 * u
        sl_top_y = 2.35
        sl_end_y = front_hill_y(28.13) + 0.05
        sl_y = sl_top_y - (sl_top_y - sl_end_y) * (u ** 1.35) + 0.08
        artists.append(ax.add_patch(patches.FancyBboxPatch(
            (sl_x - 0.08, sl_y), 0.16, 0.23,
            boxstyle="round,pad=0.01,rounding_size=0.04",
            facecolor='#9B5DE5', edgecolor='#222', linewidth=0.6, alpha=npc_alpha, zorder=5.72,
        )))
        artists.append(ax.add_patch(patches.Circle(
            (sl_x + 0.02, sl_y + 0.31), 0.095,
            facecolor='#F7D1B5', edgecolor='#C69C72', linewidth=0.5, alpha=npc_alpha, zorder=5.75,
        )))
        artists.append(ax.add_patch(patches.Ellipse(
            (sl_x + 0.01, sl_y + 0.37), 0.19, 0.09,
            facecolor='#5C372A', edgecolor='none', alpha=npc_alpha, zorder=5.78,
        )))

    # 3) Child running & playing near the bench/grass (x = 23.6 .. 25.7)
    npc_x = 24.65 + 1.05 * np.sin(0.055 * t + 1.0)
    npc_dir = 1 if np.cos(0.055 * t + 1.0) >= 0 else -1
    npc_gy = front_hill_y(npc_x)
    artists.extend(draw_child_figure(
        ax=ax,
        x=npc_x,
        ground_y=npc_gy,
        scale=0.84,
        step_phase=0.35 * t,
        hold_hand_pos=None,
        hold_side=npc_dir,
        shirt_color='#52B788',
        pants_color='#2B2D42',
        hair_color='#6C3428',
        skin_color='#F1C29B',
        shoe_color='#FFD166',
        hair_style='tousled',
        z_base=6.6,
        facing=npc_dir,
        stride_amp=0.45,
        lean=npc_dir * 0.06,
    ))

    return artists


def draw_rain(ax, t, cam_x=0.0, rain=0.0, day_blend=1.0):
    """Draw diagonal falling rain streaks and splash ripples in the current camera frame."""
    artists = []
    if rain <= 0.02:
        return artists

    drop_color = lerp((0.68, 0.80, 0.95), (0.82, 0.90, 0.98), day_blend)
    for rx0, ry0, length, speed_mul in raindrops:
        fall_t = t * 0.38 * speed_mul
        ry = (ry0 - fall_t) % (height + 0.8) - 0.2
        rx = cam_x + ((rx0 - 0.24 * fall_t) % (view_width + 1.0) - 0.5)
        dx = -0.09 * (length / 0.3)
        dy = -length
        artists.extend(ax.plot(
            [rx, rx + dx],
            [ry, ry + dy],
            color=drop_color,
            linewidth=0.95,
            alpha=0.52 * rain,
            zorder=14.0,
        ))

    for i in range(10):
        sx = cam_x + ((0.7 + i * 1.15 + 0.3 * np.sin(0.7 * t + i)) % view_width)
        sy = front_hill_y(sx) - 0.02
        phase = (0.25 * t + i * 0.37) % 1.0
        rw = 0.04 + 0.09 * phase
        artists.append(ax.add_patch(patches.Ellipse(
            (sx, sy),
            rw, 0.022,
            facecolor='none',
            edgecolor=drop_color,
            linewidth=0.8,
            alpha=(1.0 - phase) * 0.55 * rain,
            zorder=14.1,
        )))

    return artists


def draw_child_figure(
    ax,
    x,
    ground_y,
    scale,
    step_phase,
    hold_hand_pos,
    hold_side,
    shirt_color,
    pants_color,
    hair_color,
    skin_color,
    shoe_color,
    hair_style,
    z_base,
    facing=1,
    stride_amp=0.44,
    lean=0.06,
):
    """
    Draw a child with realistic 2-joint articulated legs (thigh + shin + foot contact)
    and articulated arms (shoulder + elbow + hand).
    """
    artists = []
    thigh_len = 0.22 * scale
    shin_len = 0.21 * scale

    # Compute both legs relative to the hip first so lowest foot touches ground_y cleanly
    leg_geoms = []
    for side_idx, phi in enumerate((step_phase, step_phase + np.pi)):
        # Thigh swings forward/back
        thigh_ang = facing * stride_amp * np.sin(phi)
        # Knee bends naturally backward during swing/lift-off
        knee_bend = 0.12 + 0.55 * max(0.0, np.cos(phi))
        shin_ang = thigh_ang - facing * knee_bend

        hip_dx = (0.045 if side_idx == 1 else -0.045) * scale
        knee_dx = hip_dx + thigh_len * np.sin(thigh_ang)
        knee_dy = -thigh_len * np.cos(thigh_ang)
        foot_dx = knee_dx + shin_len * np.sin(shin_ang)
        foot_dy = knee_dy - shin_len * np.cos(shin_ang)

        # Tilt shoe slightly with shin angle
        foot_pitch = np.rad2deg(shin_ang) * 0.35
        leg_geoms.append((side_idx, hip_dx, knee_dx, knee_dy, foot_dx, foot_dy, foot_pitch))

    lowest_foot_dy = min(g[5] for g in leg_geoms)
    hip_y = ground_y - lowest_foot_dy + 0.015 * scale

    torso_h = 0.43 * scale
    torso_w = 0.27 * scale
    torso_dx = lean * torso_h
    shoulder_x = x + torso_dx * 0.85
    shoulder_y = hip_y + torso_h - 0.05 * scale
    head_r = 0.172 * scale
    head_x = x + torso_dx * 1.05
    head_y = hip_y + torso_h + head_r + 0.02 * scale

    # Draw articulated legs (thigh -> knee -> foot + shoe)
    for side_idx, hip_dx, knee_dx, knee_dy, foot_dx, foot_dy, foot_pitch in leg_geoms:
        z_leg = z_base + (0.1 if side_idx == 0 else 0.45)
        hx, hy = x + hip_dx, hip_y + 0.03 * scale
        kx, ky = x + knee_dx, hip_y + knee_dy
        fx, fy = x + foot_dx, hip_y + foot_dy

        artists.extend(ax.plot(
            [hx, kx, fx],
            [hy, ky, fy],
            color=pants_color,
            linewidth=5.8 * scale,
            solid_capstyle='round',
            solid_joinstyle='round',
            zorder=z_leg,
        ))
        artists.append(ax.add_patch(patches.Ellipse(
            (fx + facing * 0.03 * scale, fy + 0.012 * scale),
            0.145 * scale,
            0.072 * scale,
            angle=foot_pitch,
            facecolor=shoe_color,
            edgecolor='#1A1A1A',
            linewidth=0.7,
            zorder=z_leg + 0.05,
        )))

    # Free / swinging arm (2-segment shoulder -> elbow -> hand)
    upper_arm = 0.18 * scale
    fore_arm = 0.17 * scale
    if hold_hand_pos is None:
        arm_sides = [(-1, step_phase), (1, step_phase + np.pi)]
    else:
        arm_sides = [(-hold_side, step_phase + (0.0 if hold_side == 1 else np.pi))]

    for a_side, a_phi in arm_sides:
        sh_x = shoulder_x + a_side * (torso_w * 0.42)
        arm_ang = -facing * (stride_amp * 0.85) * np.sin(a_phi) + a_side * 0.14
        elbow_bend = 0.25 + 0.35 * max(0.0, np.sin(a_phi))
        fore_ang = arm_ang + facing * elbow_bend

        el_x = sh_x + upper_arm * np.sin(arm_ang)
        el_y = shoulder_y - upper_arm * np.cos(arm_ang)
        ha_x = el_x + fore_arm * np.sin(fore_ang)
        ha_y = el_y - fore_arm * np.cos(fore_ang)

        z_arm = z_base + (0.2 if a_side != facing else 0.9)
        artists.extend(ax.plot(
            [sh_x, el_x, ha_x],
            [shoulder_y, el_y, ha_y],
            color=shirt_color,
            linewidth=4.6 * scale,
            solid_capstyle='round',
            solid_joinstyle='round',
            zorder=z_arm,
        ))
        artists.append(ax.add_patch(patches.Circle(
            (ha_x, ha_y),
            0.040 * scale,
            facecolor=skin_color,
            edgecolor='#C69C72',
            linewidth=0.6,
            zorder=z_arm + 0.05,
        )))

    # Rounded torso with subtle lean
    torso_center_x = x + torso_dx * 0.45
    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (torso_center_x - torso_w / 2, hip_y),
        torso_w,
        torso_h,
        boxstyle=f"round,pad=0.02,rounding_size={0.08 * scale}",
        facecolor=shirt_color,
        edgecolor='#222831',
        linewidth=0.9,
        zorder=z_base + 0.5,
    )))

    artists.append(ax.add_patch(patches.Rectangle(
        (torso_center_x - torso_w / 2 - 0.01, hip_y + torso_h * 0.42),
        torso_w + 0.02,
        0.07 * scale,
        facecolor='#FFF8E7',
        edgecolor='none',
        alpha=0.85,
        zorder=z_base + 0.55,
    )))

    artists.append(ax.add_patch(patches.Rectangle(
        (head_x - 0.035 * scale, hip_y + torso_h - 0.01 * scale),
        0.07 * scale,
        0.06 * scale,
        facecolor=skin_color,
        edgecolor='none',
        zorder=z_base + 0.55,
    )))

    artists.append(ax.add_patch(patches.Circle(
        (head_x, head_y),
        head_r,
        facecolor=skin_color,
        edgecolor='#C69C72',
        linewidth=0.8,
        zorder=z_base + 0.7,
    )))

    # Hair oriented opposite to facing direction for ponytail
    if hair_style == 'ponytail':
        pony_bob = 0.025 * np.sin(step_phase * 2) * scale
        artists.append(ax.add_patch(patches.Ellipse(
            (head_x - facing * 0.15 * scale, head_y + 0.04 * scale + pony_bob),
            0.13 * scale,
            0.22 * scale,
            angle=facing * 28,
            facecolor=hair_color,
            edgecolor='#1E120D',
            linewidth=0.6,
            zorder=z_base + 0.64,
        )))
        artists.append(ax.add_patch(patches.Circle(
            (head_x - facing * 0.12 * scale, head_y + 0.11 * scale),
            0.032 * scale,
            facecolor='#FF476F',
            edgecolor='none',
            zorder=z_base + 0.88,
        )))
        artists.append(ax.add_patch(patches.Ellipse(
            (head_x - facing * 0.01 * scale, head_y + 0.12 * scale),
            head_r * 1.98,
            head_r * 0.95,
            angle=facing * 4,
            facecolor=hair_color,
            edgecolor='#1E120D',
            linewidth=0.6,
            zorder=z_base + 0.85,
        )))
    else:
        artists.append(ax.add_patch(patches.Ellipse(
            (head_x - facing * 0.01 * scale, head_y + 0.125 * scale),
            head_r * 1.98,
            head_r * 0.95,
            angle=-facing * 5,
            facecolor=hair_color,
            edgecolor='#1E120D',
            linewidth=0.6,
            zorder=z_base + 0.85,
        )))
        artists.append(ax.add_patch(patches.Ellipse(
            (head_x + facing * 0.06 * scale, head_y + 0.15 * scale),
            0.12 * scale,
            0.07 * scale,
            angle=-facing * 25,
            facecolor=hair_color,
            edgecolor='none',
            zorder=z_base + 0.86,
        )))

    look_x = 0.038 * scale * facing
    eye_y = head_y + 0.025 * scale
    for ex in [head_x - 0.045 * scale + look_x, head_x + 0.045 * scale + look_x]:
        artists.append(ax.add_patch(patches.Circle(
            (ex, eye_y), 0.019 * scale, facecolor='#1E1E24', zorder=z_base + 0.9,
        )))
        artists.append(ax.add_patch(patches.Circle(
            (ex + facing * 0.005 * scale, eye_y + 0.006 * scale),
            0.006 * scale, facecolor='white', zorder=z_base + 0.95,
        )))

    for cx_c in [head_x - 0.08 * scale + look_x * 0.6, head_x + 0.08 * scale + look_x * 0.6]:
        artists.append(ax.add_patch(patches.Circle(
            (cx_c, head_y - 0.02 * scale),
            0.026 * scale, facecolor='#FF8FA3', alpha=0.55, zorder=z_base + 0.82,
        )))
    artists.append(ax.add_patch(patches.Arc(
        (head_x + look_x * 0.8, head_y - 0.025 * scale),
        0.10 * scale,
        0.075 * scale,
        angle=0,
        theta1=200,
        theta2=340,
        color='#5C372A',
        linewidth=1.3,
        zorder=z_base + 0.9,
    )))

    # Balloon-holding arm reaching naturally to hold_hand_pos
    if hold_hand_pos is not None:
        in_sh_x = shoulder_x + hold_side * (torso_w * 0.42)
        hx, hy = hold_hand_pos
        elbow_x = 0.5 * (in_sh_x + hx) + hold_side * 0.05 * scale
        elbow_y = 0.5 * (shoulder_y + hy) - 0.05 * scale

        artists.extend(ax.plot(
            [in_sh_x, elbow_x, hx],
            [shoulder_y, elbow_y, hy],
            color=shirt_color,
            linewidth=4.6 * scale,
            solid_capstyle='round',
            solid_joinstyle='round',
            zorder=z_base + 1.0,
        ))
        artists.append(ax.add_patch(patches.Circle(
            (hx, hy),
            0.042 * scale,
            facecolor=skin_color,
            edgecolor='#C69C72',
            linewidth=0.7,
            zorder=z_base + 1.2,
        )))

    return artists


def draw_balloon_and_string(
    ax,
    grip_x,
    grip_y,
    t,
    day_blend=1.0,
    balloon_color='#FF476F',
    edge_color='#C9184A',
    shine_color='#FF7597',
    wind_lag=-0.12,
    phase_offset=0.0,
    show_tail=True,
    scale=1.0,
):
    """Draw an individual glossy balloon tethered by a curved ribbon that lags naturally with motion."""
    artists = []
    tilt_deg = np.clip(wind_lag * 42.0 + 4.5 * np.sin(0.11 * t + phase_offset), -22.0, 22.0)
    theta = np.deg2rad(tilt_deg)

    balloon_x = grip_x + wind_lag + 0.16 * np.sin(0.09 * t + phase_offset)
    balloon_y = grip_y + (1.42 + 0.09 * np.sin(0.14 * t + phase_offset)) * scale
    bw, bh = 0.86 * scale, 1.05 * scale

    knot_x = balloon_x + (bh / 2.0) * np.sin(theta)
    knot_y = balloon_y - (bh / 2.0) * np.cos(theta)

    ribbon_color = lerp((0.973, 0.914, 0.631), (1.0, 0.976, 0.859), day_blend)
    s = np.linspace(0, 1, 28)
    ctrl_x = 0.5 * (grip_x + knot_x) + wind_lag * 0.4 + 0.10 * np.sin(0.16 * t + phase_offset)
    ctrl_y = 0.5 * (grip_y + knot_y)
    ribbon_x = (1 - s) ** 2 * grip_x + 2 * (1 - s) * s * ctrl_x + s ** 2 * knot_x
    ribbon_y = (1 - s) ** 2 * grip_y + 2 * (1 - s) * s * ctrl_y + s ** 2 * knot_y
    artists.extend(ax.plot(ribbon_x, ribbon_y, color=ribbon_color, linewidth=1.6, zorder=10.5))

    if show_tail:
        tail_s = np.linspace(0, 1, 10)
        tail_x = grip_x + wind_lag * 0.35 * tail_s + 0.03 * np.sin(0.25 * t + 4 * tail_s + phase_offset)
        tail_y = grip_y - 0.18 * tail_s
        artists.extend(ax.plot(tail_x, tail_y, color=ribbon_color, linewidth=1.4, zorder=10.5))

    halo_scale = 1.0 - 0.65 * day_blend
    if halo_scale > 0.05:
        for r_halo, a_halo in [(0.82 * scale, 0.04), (0.66 * scale, 0.06), (0.52 * scale, 0.09)]:
            artists.append(ax.add_patch(patches.Circle(
                (balloon_x, balloon_y),
                r_halo,
                facecolor=shine_color,
                edgecolor='none',
                alpha=(a_halo + 0.015 * np.sin(0.18 * t + phase_offset)) * halo_scale,
                zorder=11.0,
            )))

    artists.append(ax.add_patch(patches.Polygon(
        [
            (knot_x, knot_y + 0.01),
            (knot_x - 0.045 * scale, knot_y - 0.065 * scale),
            (knot_x + 0.045 * scale, knot_y - 0.065 * scale),
        ],
        closed=True,
        facecolor=edge_color,
        edgecolor='#590D22',
        linewidth=0.6,
        zorder=11.4,
    )))

    artists.append(ax.add_patch(patches.Ellipse(
        (balloon_x, balloon_y),
        bw,
        bh,
        angle=tilt_deg,
        facecolor=balloon_color,
        edgecolor=edge_color,
        linewidth=1.3,
        zorder=11.5,
    )))

    artists.append(ax.add_patch(patches.Ellipse(
        (balloon_x - 0.09 * scale, balloon_y + 0.12 * scale),
        bw * 0.56,
        bh * 0.62,
        angle=tilt_deg,
        facecolor=shine_color,
        edgecolor='none',
        alpha=0.45,
        zorder=11.6,
    )))

    artists.append(ax.add_patch(patches.Arc(
        (balloon_x - 0.03 * scale, balloon_y + 0.05 * scale),
        bw * 0.68,
        bh * 0.76,
        angle=tilt_deg,
        theta1=110,
        theta2=158,
        color='#FFF5F8',
        linewidth=2.6,
        capstyle='round',
        alpha=0.85,
        zorder=11.7,
    )))

    return artists


def draw_train(ax, loco_x, t, boarded=False, day_blend=1.0):
    """Draw the left-facing train running on the background track (zorder 4.1..4.6)."""
    artists = []
    if loco_x is None:
        return artists

    rail_top = track_y + 0.05
    car_x = loco_x + 2.10
    wheel_rot = -loco_x * 3.5

    # Steam puffs trailing backward from the locomotive stack
    stack_x = loco_x - 0.52
    stack_top_y = rail_top + 1.06
    for i in range(6):
        age = ((t * 0.05 + i / 6.0) % 1.0)
        px = stack_x + 0.95 * age + 0.06 * np.sin(0.2 * t + i)
        py = stack_top_y + 0.10 + 0.85 * age
        pr = 0.08 + 0.16 * age
        artists.append(ax.add_patch(patches.Circle(
            (px, py), pr,
            facecolor='#E2E8F0', edgecolor='none',
            alpha=0.55 * (1.0 - age), zorder=4.15,
        )))

    artists.extend(ax.plot(
        [loco_x + 0.94, car_x - 0.92],
        [rail_top + 0.25, rail_top + 0.25],
        color='#222831', linewidth=3.0, zorder=4.2,
    ))

    # --- Passenger Carriage ---
    car_w, car_h = 1.88, 0.86
    car_bottom = rail_top + 0.20
    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (car_x - car_w / 2, car_bottom),
        car_w,
        car_h,
        boxstyle="round,pad=0.02,rounding_size=0.07",
        facecolor='#2A6F97',
        edgecolor='#133C55',
        linewidth=1.2,
        zorder=4.35,
    )))
    artists.append(ax.add_patch(patches.Rectangle(
        (car_x - car_w / 2 - 0.01, car_bottom + 0.18),
        car_w + 0.02, 0.09,
        facecolor='#FFD166', edgecolor='none', zorder=4.4,
    )))
    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (car_x - car_w / 2 - 0.04, car_bottom + car_h - 0.02),
        car_w + 0.08, 0.11,
        boxstyle="round,pad=0.01,rounding_size=0.05",
        facecolor='#1D3557', edgecolor='#0F1D32', linewidth=0.8, zorder=4.42,
    )))

    win_xs = [car_x - 0.56, car_x, car_x + 0.56]
    for wx in win_xs:
        artists.append(ax.add_patch(patches.FancyBboxPatch(
            (wx - 0.19, car_bottom + 0.36),
            0.38, 0.34,
            boxstyle="round,pad=0.01,rounding_size=0.04",
            facecolor='#FFE8A3', edgecolor='#133C55', linewidth=1.0, zorder=4.45,
        )))

    # When boarded, both children sit in separate windows, EACH holding their own balloon!
    if boarded:
        child_specs = [
            (car_x - 0.56, '#F7D1B5', '#4A2C2A', '#3A86FF', False, '#FF476F', '#C9184A', '#FF7597', -0.06, 0.0),
            (car_x + 0.56, '#F1C29B', '#2B1B17', '#FF9F1C', True, '#FFB703', '#D97706', '#FFD166', 0.16, 1.3),
        ]
        for cx_win, skin, hair, shirt, has_pony, b_col, b_edge, b_shine, b_lag, b_ph in child_specs:
            cy_head = car_bottom + 0.53
            artists.append(ax.add_patch(patches.Ellipse(
                (cx_win, car_bottom + 0.40), 0.24, 0.14,
                facecolor=shirt, edgecolor='none', zorder=4.48,
            )))
            artists.append(ax.add_patch(patches.Circle(
                (cx_win, cy_head), 0.105,
                facecolor=skin, edgecolor='#C69C72', linewidth=0.6, zorder=4.50,
            )))
            artists.append(ax.add_patch(patches.Ellipse(
                (cx_win, cy_head + 0.07), 0.21, 0.10,
                facecolor=hair, edgecolor='none', zorder=4.52,
            )))
            if has_pony:
                artists.append(ax.add_patch(patches.Circle(
                    (cx_win + 0.09, cy_head + 0.07), 0.025,
                    facecolor='#FF476F', edgecolor='none', zorder=4.53,
                )))
            for ex in (cx_win - 0.032, cx_win + 0.032):
                artists.append(ax.add_patch(patches.Circle(
                    (ex, cy_head + 0.01), 0.014, facecolor='#1E1E24', zorder=4.54,
                )))
            artists.append(ax.add_patch(patches.Arc(
                (cx_win, cy_head - 0.025), 0.07, 0.05,
                theta1=200, theta2=340, color='#5C372A', linewidth=1.1, zorder=4.54,
            )))

            gx = cx_win + 0.16
            gy = car_bottom + 0.56
            artists.append(ax.add_patch(patches.Circle(
                (gx, gy), 0.034, facecolor=skin, edgecolor='#C69C72', linewidth=0.5, zorder=10.8,
            )))
            artists.extend(draw_balloon_and_string(
                ax, gx, gy, t, day_blend,
                balloon_color=b_col, edge_color=b_edge, shine_color=b_shine,
                wind_lag=b_lag, phase_offset=b_ph, show_tail=False, scale=0.88,
            ))

    for wx in [car_x - 0.62, car_x - 0.34, car_x + 0.34, car_x + 0.62]:
        artists.append(ax.add_patch(patches.Circle(
            (wx, rail_top + 0.11), 0.11, facecolor='#2B2D42', edgecolor='#8D99AE', linewidth=1.3, zorder=4.55,
        )))

    # --- Left-Facing Locomotive ---
    loco_bottom = rail_top + 0.20
    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (loco_x - 0.76, loco_bottom + 0.04),
        1.28, 0.58,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor='#C9184A', edgecolor='#800F2F', linewidth=1.2, zorder=4.38,
    )))
    for bx in [loco_x - 0.36, loco_x + 0.09]:
        artists.append(ax.add_patch(patches.Rectangle(
            (bx, loco_bottom + 0.02), 0.06, 0.62, facecolor='#FFD166', edgecolor='none', zorder=4.42,
        )))

    artists.append(ax.add_patch(patches.Polygon(
        [
            (stack_x - 0.07, loco_bottom + 0.62),
            (stack_x + 0.07, loco_bottom + 0.62),
            (stack_x + 0.11, stack_top_y),
            (stack_x - 0.11, stack_top_y),
        ],
        closed=True,
        facecolor='#2B2D42', edgecolor='#1A1B26', linewidth=0.8, zorder=4.35,
    )))

    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (loco_x + 0.40, loco_bottom + 0.02),
        0.54, 0.92,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='#A4133C', edgecolor='#590D22', linewidth=1.1, zorder=4.42,
    )))
    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (loco_x + 0.34, loco_bottom + 0.92),
        0.66, 0.10,
        boxstyle="round,pad=0.01,rounding_size=0.04",
        facecolor='#2B2D42', edgecolor='#14151E', linewidth=0.8, zorder=4.46,
    )))
    artists.append(ax.add_patch(patches.FancyBboxPatch(
        (loco_x + 0.54, loco_bottom + 0.48),
        0.26, 0.30,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor='#FFE8A3', edgecolor='#590D22', linewidth=0.8, zorder=4.48,
    )))

    artists.append(ax.add_patch(patches.Polygon(
        [
            (loco_x - 0.76, loco_bottom + 0.02),
            (loco_x - 1.04, loco_bottom - 0.06),
            (loco_x - 0.76, loco_bottom + 0.24),
        ],
        closed=True,
        facecolor='#2B2D42', edgecolor='#14151E', linewidth=0.8, zorder=4.38,
    )))

    hl_x, hl_y = loco_x - 0.79, loco_bottom + 0.42
    artists.append(ax.add_patch(patches.Circle(
        (hl_x, hl_y), 0.075, facecolor='#FFF3B0', edgecolor='#FFB703', linewidth=1.0, zorder=4.5,
    )))
    beam_alpha = 0.20 * (1.0 - 0.65 * day_blend)
    artists.append(ax.add_patch(patches.Polygon(
        [
            (hl_x - 0.04, hl_y + 0.04),
            (hl_x - 2.40, hl_y + 0.45),
            (hl_x - 2.40, hl_y - 0.35),
            (hl_x - 0.04, hl_y - 0.04),
        ],
        closed=True,
        facecolor='#FFF3B0', edgecolor='none', alpha=beam_alpha, zorder=4.1,
    )))

    wheel_specs = [(loco_x + 0.66, 0.18), (loco_x + 0.16, 0.18), (loco_x - 0.42, 0.13)]
    for wx, wr in wheel_specs:
        wy = rail_top + wr
        artists.append(ax.add_patch(patches.Circle(
            (wx, wy), wr, facecolor='#2B2D42', edgecolor='#8D99AE', linewidth=1.6, zorder=4.55,
        )))
        artists.append(ax.add_patch(patches.Circle(
            (wx, wy), wr * 0.35, facecolor='#E63946', edgecolor='none', zorder=4.58,
        )))
    rod_dx = 0.09 * np.cos(wheel_rot)
    rod_dy = 0.09 * np.sin(wheel_rot)
    artists.extend(ax.plot(
        [loco_x + 0.16 + rod_dx, loco_x + 0.66 + rod_dx],
        [rail_top + 0.18 + rod_dy, rail_top + 0.18 + rod_dy],
        color='#CBD5E1', linewidth=2.4, solid_capstyle='round', zorder=4.6,
    ))

    return artists


def draw_children_outdoors(ax, group_x, group_y, step_phase, t, day_blend=1.0, facing=1, vel_x=0.0, running=False):
    """Draw the two main children outdoors, each holding their OWN balloon with realistic movement."""
    artists = []
    c1_x = group_x - 0.44
    c2_x = group_x + 0.44
    if group_x < 35.8:
        c1_ground = front_hill_y(c1_x)
        c2_ground = front_hill_y(c2_x)
    else:
        c1_ground = group_y
        c2_ground = group_y

    stride_amp = 0.60 if running else 0.42
    lean = facing * (0.14 if running else 0.05)
    wind_lag = np.clip(-vel_x * 1.9, -0.45, 0.45)

    # Child 1 (left, blue shirt) holds Coral-Red balloon in their left (outer) hand
    c1_hand = (c1_x - 0.24 + facing * 0.05, c1_ground + 0.90 + 0.025 * np.sin(step_phase))
    artists.extend(draw_balloon_and_string(
        ax, c1_hand[0], c1_hand[1], t, day_blend,
        balloon_color='#FF476F', edge_color='#C9184A', shine_color='#FF7597',
        wind_lag=wind_lag - 0.08, phase_offset=0.0, scale=0.95,
    ))

    # Child 2 (right, orange shirt) holds Sunny Gold balloon in their right (outer) hand
    c2_hand = (c2_x + 0.24 + facing * 0.05, c2_ground + 0.86 + 0.025 * np.sin(step_phase + 0.9))
    artists.extend(draw_balloon_and_string(
        ax, c2_hand[0], c2_hand[1], t, day_blend,
        balloon_color='#FFB703', edge_color='#D97706', shine_color='#FFD166',
        wind_lag=wind_lag + 0.06, phase_offset=1.6, scale=0.90,
    ))

    artists.extend(draw_child_figure(
        ax=ax,
        x=c1_x,
        ground_y=c1_ground,
        scale=1.04,
        step_phase=step_phase,
        hold_hand_pos=c1_hand,
        hold_side=-1,
        shirt_color='#3A86FF',
        pants_color='#1D3557',
        hair_color='#4A2C2A',
        skin_color='#F7D1B5',
        shoe_color='#E63946',
        hair_style='tousled',
        z_base=10.0,
        facing=facing,
        stride_amp=stride_amp,
        lean=lean,
    ))

    artists.extend(draw_child_figure(
        ax=ax,
        x=c2_x,
        ground_y=c2_ground,
        scale=0.95,
        step_phase=step_phase + 0.85,
        hold_hand_pos=c2_hand,
        hold_side=1,
        shirt_color='#FF9F1C',
        pants_color='#2B4570',
        hair_color='#2B1B17',
        skin_color='#F1C29B',
        shoe_color='#2EC4B6',
        hair_style='ponytail',
        z_base=12.0,
        facing=facing,
        stride_amp=stride_amp,
        lean=lean,
    ))

    return artists


def draw_mode_buttons(ax, cam_x, is_day_target, phase, rain_active=False):
    """Draw clickable D (Day), N (Night), P (Play), and R (Rain) pills anchored to the camera."""
    artists = []
    buttons = [
        ('D', 0.24, is_day_target, '#FFD166', '#1D2D44'),
        ('N', 0.74, not is_day_target, '#3D5A80', '#FFF3B0'),
        ('P: Play', 1.38, phase in ('leaving_home', 'playing'), '#52B788', '#081C15'),
        ('R: Rain', 2.46, rain_active and phase in ('rain_to_train', 'train_boarding', 'train_home', 'walk_into_home'), '#48CAE4', '#03045E'),
    ]
    for label, x_off, active, active_bg, active_fg in buttons:
        x0 = cam_x + x_off
        w = 0.42 if len(label) == 1 else 0.98
        bg = active_bg if active else (0.15, 0.20, 0.30)
        fg = active_fg if active else '#E2E8F0'
        alpha = 0.94 if active else 0.52
        edge = '#FFFFFF' if active else '#94A3B8'
        artists.append(ax.add_patch(patches.FancyBboxPatch(
            (x0, 5.44),
            w,
            0.34,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=bg,
            edgecolor=edge,
            linewidth=1.1 if active else 0.7,
            alpha=alpha,
            zorder=15.0,
        )))
        artists.append(ax.text(
            x0 + w / 2.0,
            5.61,
            label,
            ha='center',
            va='center',
            fontsize=9.2,
            fontweight='bold',
            color=fg,
            alpha=0.98 if active else 0.80,
            zorder=15.1,
        ))
    return artists


def _clear_artists(artist_list):
    for artist in artist_list:
        artist.remove()
    artist_list.clear()


def create_initial_state():
    """Return initial interactive story state starting at Home (camera x=0..12) in daytime."""
    return {
        't': 0,
        'phase': 'home',
        'phase_t': 0,
        'cam_x': home_cam_x,
        'child_x': home_door_x,
        'vel_x': 0.0,
        'step_phase': 0.0,
        'facing': 1,
        'loco_x': None,
        'rain': 0.0,
        'return_with_rain': False,
        'day_blend': 1.0,
        'target_blend': 1.0,
        'bg_key': None,
        'bg_artists': [],
        'fg_artists': [],
    }


def step_story_state(state):
    """Advance the interactive story, realistic movement, train journey, and camera by one frame."""
    state['t'] += 1
    state['phase_t'] += 1
    prev_x = state['child_x']

    diff = state['target_blend'] - state['day_blend']
    if abs(diff) > 1e-4:
        step = 0.055
        if abs(diff) <= step:
            state['day_blend'] = state['target_blend']
        else:
            state['day_blend'] += step * np.sign(diff)

    phase = state['phase']

    if phase == 'home':
        state['cam_x'] = home_cam_x
        state['rain'] = max(0.0, state['rain'] - 0.05)
        state['return_with_rain'] = False
        if state['loco_x'] is not None:
            state['loco_x'] -= 0.26
            if state['loco_x'] < -5.5:
                state['loco_x'] = None

    elif phase == 'leaving_home':
        state['rain'] = max(0.0, state['rain'] - 0.05)
        state['facing'] = 1
        if state['child_x'] < play_center_x:
            state['child_x'] = min(play_center_x, state['child_x'] + 0.17)
            state['step_phase'] += 0.34
        target_cam = np.clip(state['child_x'] - 6.0, home_cam_x, play_cam_x)
        state['cam_x'] += (target_cam - state['cam_x']) * 0.25
        if state['child_x'] >= play_center_x and abs(state['cam_x'] - play_cam_x) < 0.05:
            state['cam_x'] = play_cam_x
            state['phase'] = 'playing'
            state['phase_t'] = 0

    elif phase == 'playing':
        state['cam_x'] = play_cam_x
        state['rain'] = max(0.0, state['rain'] - 0.05)
        play_x = play_center_x + 1.55 * np.sin(0.042 * state['phase_t'])
        dx = play_x - state['child_x']
        if abs(dx) > 0.08:
            move = np.clip(dx, -0.08, 0.08)
            state['child_x'] += move
            state['facing'] = 1 if move >= 0 else -1
        else:
            state['facing'] = 1 if (play_x >= state['child_x']) else -1
            state['child_x'] = play_x
        state['step_phase'] += 0.26

    elif phase == 'rain_to_train':
        if state['return_with_rain']:
            state['rain'] = min(1.0, state['rain'] + 0.05)
        state['facing'] = 1
        if state['child_x'] < play_stop_x:
            state['child_x'] = min(play_stop_x, state['child_x'] + 0.19)
            state['step_phase'] += 0.46
        target_cam = np.clip(state['child_x'] - 6.0, play_cam_x, train_cam_x)
        state['cam_x'] += (target_cam - state['cam_x']) * 0.25
        if state['child_x'] >= play_stop_x and abs(state['cam_x'] - train_cam_x) < 0.05:
            state['cam_x'] = train_cam_x
            state['step_phase'] = 0.0
            state['phase'] = 'train_boarding'
            state['phase_t'] = 0
            # Train emerges from inside the RIGHT-side tunnel!
            state['loco_x'] = tunnel_x + 0.6
            state['board_wait'] = 0

    elif phase == 'train_boarding':
        state['cam_x'] = train_cam_x
        if state['return_with_rain']:
            state['rain'] = min(1.0, state['rain'] + 0.05)
        stop_loco_x = play_stop_x - 2.10  # car_x == play_stop_x
        if state['loco_x'] is None:
            state['loco_x'] = tunnel_x + 0.6
        if state['loco_x'] > stop_loco_x + 0.01:
            dist = state['loco_x'] - stop_loco_x
            state['loco_x'] -= max(0.08, min(0.24, dist * 0.12))
        else:
            state['loco_x'] = stop_loco_x
            state['board_wait'] = state.get('board_wait', 0) + 1
            if state['board_wait'] >= 20:
                state['phase'] = 'train_home'
                state['phase_t'] = 0
                state['home_wait'] = 0

    elif phase == 'train_home':
        if state['return_with_rain']:
            state['rain'] = min(1.0, state['rain'] + 0.05)
        home_loco_x = home_stop_x - 2.10  # car_x == home_stop_x
        if state['loco_x'] > home_loco_x + 0.01:
            dist = state['loco_x'] - home_loco_x
            state['loco_x'] -= max(0.10, min(0.32, dist * 0.08))
            car_x = state['loco_x'] + 2.10
            target_cam = np.clip(car_x - 6.0, home_cam_x, train_cam_x)
            state['cam_x'] += (target_cam - state['cam_x']) * 0.25
        else:
            state['loco_x'] = home_loco_x
            state['cam_x'] += (home_cam_x - state['cam_x']) * 0.25
            state['home_wait'] = state.get('home_wait', 0) + 1
            if state['home_wait'] >= 16 and abs(state['cam_x'] - home_cam_x) < 0.05:
                state['cam_x'] = home_cam_x
                state['phase'] = 'walk_into_home'
                state['phase_t'] = 0
                state['child_x'] = home_stop_x
                state['facing'] = -1
                state['step_phase'] = 0.0

    elif phase == 'walk_into_home':
        state['cam_x'] = home_cam_x
        # Train continues traveling along the track past Home and off-screen left
        if state['loco_x'] is not None:
            state['loco_x'] -= 0.24
            if state['loco_x'] < -5.5:
                state['loco_x'] = None
        state['facing'] = -1
        if state['child_x'] > home_door_x:
            state['child_x'] = max(home_door_x, state['child_x'] - 0.09)
            state['step_phase'] += 0.36
        else:
            state['rain'] = max(0.0, state['rain'] - 0.06)
            if state['rain'] <= 0.01:
                state['rain'] = 0.0
                state['phase'] = 'home'
                state['phase_t'] = 0

    state['vel_x'] = state['child_x'] - prev_x


def trigger_action(state, action, with_rain=True):
    """Handle 'play' (P) and 'return_train' (R rain or N night at playground) actions cleanly."""
    if action == 'play':
        if state['phase'] == 'home':
            state['phase'] = 'leaving_home'
            state['phase_t'] = 0
            state['child_x'] = home_door_x
            state['step_phase'] = 0.0
            state['facing'] = 1
    elif action == 'return_train':
        if state['phase'] in ('leaving_home', 'playing'):
            state['return_with_rain'] = with_rain
            state['phase'] = 'rain_to_train'
            state['phase_t'] = 0
        elif state['phase'] == 'home' and with_rain:
            state['return_with_rain'] = True
            state['phase'] = 'rain_to_train'
            state['phase_t'] = 0
            state['child_x'] = home_door_x
        elif with_rain and state['phase'] in ('rain_to_train', 'train_boarding', 'train_home'):
            state['return_with_rain'] = True


def render_current_state(ax, fig, state):
    """Render world background (cached on theme/rain), camera window, NPCs, wildlife, and foreground."""
    t = state['t']
    cam_x = state['cam_x']
    blend = state['day_blend']
    rain = state['rain']
    phase = state['phase']

    ax.set_xlim(cam_x, cam_x + view_width)

    bg_key = (round(blend, 3), round(rain, 3))
    if state['bg_key'] != bg_key:
        _clear_artists(state['bg_artists'])
        state['bg_artists'].extend(draw_sky_and_landscape(ax, blend, rain))
        state['bg_key'] = bg_key

        bg_edge = lerp((0.027, 0.051, 0.122), (0.22, 0.54, 0.88), blend)
        fig.patch.set_facecolor(bg_edge)
        ax.set_facecolor(bg_edge)

    at_home = (phase == 'home')
    door_open = (phase in ('leaving_home', 'walk_into_home') and abs(state['child_x'] - home_door_x) < 0.75)
    boarded = (phase == 'train_home')
    outdoors = phase in ('leaving_home', 'playing', 'rain_to_train', 'train_boarding', 'walk_into_home')
    running = (phase == 'rain_to_train')

    cx = state['child_x']
    if cx >= 35.8:
        ramp = min(1.0, (cx - 35.8) / (play_stop_x - 35.8))
        cy = lerp(front_hill_y(cx), track_y + 0.04, ramp)
    else:
        cy = front_hill_y(cx)

    _clear_artists(state['fg_artists'])
    state['fg_artists'].extend(draw_stars_and_clouds(ax, t, cam_x, blend, rain))
    state['fg_artists'].extend(draw_celestial_body(ax, t, cam_x, blend, rain))
    state['fg_artists'].extend(draw_train(ax, state['loco_x'], t, boarded=boarded, day_blend=blend))
    state['fg_artists'].extend(draw_home_cottage(ax, t, at_home=at_home, door_open=door_open, day_blend=blend))
    state['fg_artists'].extend(draw_playground_npcs(ax, t, rain))
    state['fg_artists'].extend(draw_wildlife_and_creatures(ax, t, cam_x, blend, rain))
    if outdoors:
        state['fg_artists'].extend(draw_children_outdoors(
            ax, cx, cy, state['step_phase'], t,
            day_blend=blend, facing=state['facing'],
            vel_x=state['vel_x'], running=running,
        ))
    state['fg_artists'].extend(draw_rain(ax, t, cam_x, rain, blend))
    state['fg_artists'].extend(draw_mode_buttons(ax, cam_x, state['target_blend'] >= 0.5, phase, state['return_with_rain']))


def main():
    state = create_initial_state()

    fig, ax = plt.subplots(figsize=(12, 6), facecolor=(0.22, 0.54, 0.88))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, view_width)
    ax.set_ylim(0, height)
    ax.set_facecolor((0.22, 0.54, 0.88))
    ax.axis('off')

    def update_window_title():
        if fig.canvas.manager is not None:
            mode_text = "Day" if state['target_blend'] >= 0.5 else "Night"
            phase_labels = {
                'home': 'At Home (Press P to Play)',
                'leaving_home': 'Going Out to Playground',
                'playing': 'At Playground (Press R for Rain or N for Night)',
                'rain_to_train': 'Heading to Train Track',
                'train_boarding': 'Train Emerging from Tunnel',
                'train_home': 'Taking Train Back Home',
                'walk_into_home': 'Returning Inside Home',
            }
            p_text = phase_labels.get(state['phase'], state['phase'])
            fig.canvas.manager.set_window_title(
                f"Two Children & Balloons — {mode_text} | {p_text} | D=Day N=Night P=Play R=Rain"
            )

    def set_day_mode(is_day):
        state['target_blend'] = 1.0 if is_day else 0.0
        # Switching to Night while at/heading to the Playground sends them to take the train home
        if not is_day and state['phase'] in ('leaving_home', 'playing'):
            trigger_action(state, 'return_train', with_rain=False)
        update_window_title()

    def hit_button(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return None
        rel_x = event.xdata - state['cam_x']
        if 5.40 <= event.ydata <= 5.82:
            if 0.22 <= rel_x <= 0.68:
                return 'D'
            if 0.72 <= rel_x <= 1.18:
                return 'N'
            if 1.36 <= rel_x <= 2.38:
                return 'P'
            if 2.44 <= rel_x <= 3.46:
                return 'R'
        return None

    def is_over_celestial(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return False
        cx, cy = celestial_center(state['t'], state['cam_x'])
        return ((event.xdata - cx) ** 2 + (event.ydata - cy) ** 2) <= 0.72 ** 2

    def on_click(event):
        if event.button != 1:
            return
        toolbar = getattr(fig.canvas.manager, 'toolbar', None)
        if toolbar is not None and getattr(toolbar, 'mode', ''):
            return
        btn = hit_button(event)
        if btn == 'D':
            set_day_mode(True)
        elif btn == 'N':
            set_day_mode(False)
        elif btn == 'P':
            trigger_action(state, 'play')
            update_window_title()
        elif btn == 'R':
            trigger_action(state, 'return_train', with_rain=True)
            update_window_title()
        elif is_over_celestial(event):
            set_day_mode(state['target_blend'] < 0.5)

    def on_key(event):
        key = (event.key or '').lower()
        if key == 'n':
            set_day_mode(False)
        elif key == 'd':
            set_day_mode(True)
        elif key == 'p':
            trigger_action(state, 'play')
            update_window_title()
        elif key == 'r':
            trigger_action(state, 'return_train', with_rain=True)
            update_window_title()

    def on_motion(event):
        try:
            from PyQt6.QtCore import Qt
            interactive = hit_button(event) is not None or is_over_celestial(event)
            cursor = Qt.CursorShape.PointingHandCursor if interactive else Qt.CursorShape.ArrowCursor
            fig.canvas.setCursor(cursor)
        except Exception:
            pass

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.canvas.mpl_connect('motion_notify_event', on_motion)
    update_window_title()

    def update(_frame):
        prev_phase = state['phase']
        step_story_state(state)
        if state['phase'] != prev_phase:
            update_window_title()
        render_current_state(ax, fig, state)

    anim = FuncAnimation(
        fig,
        update,
        frames=1000,
        interval=45,
        repeat=True,
        blit=False,
    )
    plt.show()
    return anim


if __name__ == '__main__':
    main()

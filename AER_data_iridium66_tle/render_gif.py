"""Render saved TLE snapshots with orthographic 3D projection and Earth occlusion."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
import numpy as np
from PIL import Image
from sgp4.api import jday
from sgp4.propagation import gstime


def render(directory, frame_ms=700, preview=False):
    meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    texture = json.loads((directory / 'earth_texture.json').read_text(encoding='utf-8'))
    states = np.load(directory / 'states_teme.npz')
    positions = states['positions_m'] / 1000
    offsets = states['elapsed_seconds']
    radius = meta['earth_sphere_radius_m'] / 1000
    start = datetime.fromisoformat(meta['start_utc'])
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    azimuth, elevation = np.deg2rad([35, 22])
    eye = np.array([np.cos(elevation)*np.cos(azimuth),
                    np.cos(elevation)*np.sin(azimuth), np.sin(elevation)])
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
    up = np.cross(eye, right)
    projection = np.stack([right, up, eye])
    # The input texture is a published global equirectangular NASA composite.
    colors = np.array([[int(c[a:a+2], 16) for a in (1, 3, 5)]
                       for c in texture['colors']], dtype=float)
    colors = np.clip(32 + 223 * (colors / 255) ** .55, 0, 255)
    colors = colors.reshape(texture['rows'], texture['cols'], 3)
    high_resolution = directory / 'earth_texture_day.jpg'
    if high_resolution.exists():
        with Image.open(high_resolution) as image:
            colors = np.asarray(image.convert('RGB').resize((2700, 1350), Image.Resampling.LANCZOS), dtype=float)
        colors = np.clip(32 + 223 * (colors / 255) ** .55, 0, 255)
    texture_rows, texture_cols = colors.shape[:2]
    grid = np.linspace(-radius, radius, 1100)
    xx, yy = np.meshgrid(grid, grid)
    disk = xx**2 + yy**2 <= radius**2
    zz = np.sqrt(np.maximum(0, radius**2 - xx**2 - yy**2))
    inertial = xx[..., None]*right + yy[..., None]*up + zz[..., None]*eye
    latitude = np.arcsin(np.clip(inertial[..., 2]/radius, -1, 1))
    fy = np.clip((np.pi/2-latitude)/np.pi*(texture_rows-1), 0, texture_rows-1)

    def earth_image(timestamp):
        jd, fr = jday(timestamp.year, timestamp.month, timestamp.day,
                      timestamp.hour, timestamp.minute, timestamp.second)
        longitude = (np.arctan2(inertial[..., 1], inertial[..., 0])
                     - gstime(jd+fr) + np.pi) % (2*np.pi) - np.pi
        fx = (longitude+np.pi)/(2*np.pi)*(texture_cols-1)
        x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        x1 = (x0+1) % texture_cols
        y1 = np.minimum(y0+1, texture_rows-1)
        wx, wy = (fx-x0)[..., None], (fy-y0)[..., None]
        rgb = ((1-wy)*((1-wx)*colors[y0, x0]+wx*colors[y0, x1])
               + wy*((1-wx)*colors[y1, x0]+wx*colors[y1, x1]))
        return np.concatenate([rgb/255, disk[..., None].astype(float)], axis=2)

    def visible(projected):
        rho2 = projected[..., 0]**2 + projected[..., 1]**2
        return ((rho2 >= radius**2)
                | (projected[..., 2] >= np.sqrt(np.maximum(0, radius**2-rho2))))

    space = '#050b19'
    foreground, secondary = '#eaf4ff', '#a8bdd4'
    fig, ax = plt.subplots(figsize=(10.8, 10), dpi=140, facecolor=space)
    ax.set_facecolor(space)
    fig.subplots_adjust(left=.025, right=.975, top=.87, bottom=.13)
    ax.set_aspect('equal'); ax.set_xlim(-8100, 8100); ax.set_ylim(-8100, 8100); ax.axis('off')
    fig.text(.5, .962, '铱星 66 星 · 一小时动态拓扑', ha='center',
             fontproperties=font, fontsize=21, color=foreground)
    clock = fig.text(.5, .919, '', ha='center', fontproperties=font, fontsize=12, color=secondary)
    info = fig.text(.5, .087, '', ha='center', fontproperties=font, fontsize=12, color=foreground)
    fig.text(.5, .055, '荧光绿圆点：卫星及编号 0—65   浅蓝线：几何候选链路   采样间隔：120 秒',
             ha='center', fontproperties=font, fontsize=11, color=secondary)
    fig.text(.5, .025, 'TLE / SGP4 预测位置；固定三维视角，地球遮挡背面。地表纹理：NASA Blue Marble。',
             ha='center', fontproperties=font, fontsize=10, color=secondary)
    rng = np.random.default_rng(66)
    stars = rng.uniform(-8100, 8100, (250, 2))
    ax.scatter(stars[:, 0], stars[:, 1], s=rng.uniform(.3, 2.5, len(stars)),
               c='#c9ddf7', alpha=.5, linewidths=0, zorder=0)
    globe = ax.imshow(earth_image(start), origin='lower', extent=[-radius, radius, -radius, radius], zorder=1)
    frames = []
    dynamic = []
    previous = None
    report = []
    for k, offset in enumerate(offsets):
        for artist in dynamic:
            artist.remove()
        dynamic.clear()
        timestamp = start+timedelta(seconds=int(offset))
        globe.set_data(earth_image(timestamp))
        matrix = np.loadtxt(directory / 'AER_data' / f'result{k+1}.csv', delimiter=',')
        pairs = np.argwhere(np.triu(matrix > 0, 1))
        current = set(map(tuple, pairs.tolist()))
        projected = positions[k] @ projection.T
        segments = []
        fractions = np.linspace(0, 1, 45)
        for a, b in pairs:
            line = projected[a] + fractions[:, None]*(projected[b]-projected[a])
            keep = visible(line)
            for n in range(len(line)-1):
                if keep[n] and keep[n+1]:
                    segments.append(line[n:n+2, :2])
        collection = LineCollection(segments, linewidths=.75, colors='#8abde5', alpha=.65, zorder=2)
        ax.add_collection(collection); dynamic.append(collection)
        mask = visible(projected)
        for rank, n in enumerate(sorted(np.flatnonzero(mask), key=lambda n: projected[n, 2])):
            order = 3 + rank*.02
            points = ax.scatter([projected[n, 0]], [projected[n, 1]], s=160,
                                c='#39ff14', edgecolors='#bcffaf', linewidths=.6, zorder=order)
            dynamic.append(points)
            label = ax.text(projected[n, 0], projected[n, 1], str(n),
                            ha='center', va='center', fontsize=8, fontweight='medium',
                            color='#051109', zorder=order+.01)
            dynamic.append(label)
        local = timestamp.astimezone(timezone(timedelta(hours=8)))
        clock.set_text(f'{local:%Y-%m-%d %H:%M:%S} 北京时间   |   已过 {int(offset)//60:02d} 分钟')
        added, removed = (len(current-previous), len(previous-current)) if previous is not None else (0, 0)
        change = f'   |   比上一帧新增 {added} / 消失 {removed}' if previous is not None else ''
        info.set_text(f'result{k+1}.csv   |   {len(current)} 条候选链路{change}')
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        if k == 0:
            frame.save(directory / 'iridium66_1hour_preview.png')
        frames.append(frame)
        report.append({'filename':f'result{k+1}.csv', 'elapsed_seconds':int(offset),
                       'candidate_links':len(current), 'added':added, 'removed':removed,
                       'visible_nodes':int(mask.sum())})
        previous = current
        print(f'Rendered {k+1}/{len(offsets)}', flush=True)
        if preview:
            plt.close(fig)
            return
    plt.close(fig)
    # One common palette prevents palette changes between frames.
    palette_source = Image.fromarray(np.concatenate([np.array(frames[i].resize((540, 500)))
                                                    for i in [0, len(frames)//2, len(frames)-1]], axis=0))
    palette = palette_source.quantize(colors=256)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    output = directory / 'iridium66_120s_1hour.gif'
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=frame_ms,
                   loop=0, optimize=False, disposal=2)
    with Image.open(output) as gif:
        assert gif.n_frames == len(offsets)
        assert gif.size == (1512, 1400)
        assert gif.info.get('loop') == 0
    (directory / 'gif_manifest.json').write_text(json.dumps({
        'gif':output.name, 'simulation_duration_seconds':int(offsets[-1]),
        'snapshot_interval_seconds':meta['snapshot_interval_seconds'], 'frames':len(frames),
        'frame_duration_ms':frame_ms, 'playback_duration_seconds':len(frames)*frame_ms/1000,
        'camera_azimuth_degrees':35, 'camera_elevation_degrees':22,
        'projection':'Orthographic TEME, spherical Earth occlusion; GMST using UTC as UT1',
        'width':1512, 'height':1400, 'background':'space', 'node_color':'#39ff14',
        'labels':'Centered inside satellite circles', 'frame_details':report,
    }, indent=2), encoding='utf-8')
    print(f'Saved {output} ({output.stat().st_size:,} bytes)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--frame-ms', type=int, default=700)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    if args.frame_ms < 10 or args.frame_ms % 10:
        parser.error('--frame-ms must be positive and divisible by 10')
    render(args.directory.resolve(), args.frame_ms, args.preview)

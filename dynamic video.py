#coding:gbk
import pandas as pd
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Button, TextBox
import time
import threading
from star_proj import project_stars

# ================= 默认配置参数 =================
INPUT_FILE   = "stars_total.xlsx"
DEFAULT_FOV  = "8"
DEFAULT_WX   = "1.0"
DEFAULT_WY   = "0.5"
DEFAULT_TIME = "10.0"
DEFAULT_FPS  = "30"
IMAGE_SIZE   = 800    # 交互界面星图逻辑坐标范围 & 显示像素尺寸
VIDEO_SIZE   = 1024   # 输出视频像素尺寸（等比例放大）

# ================= 全局上下文 =================
ctx = {
    'anim': None,
    'is_paused': False,
    'ra': 0.0,
    'dec': 0.0,
    'fov': 0.0,
    'frame': 0,

    'w_ra': 0.0,
    'w_dec': 0.0,
    'sim_time': 0.0,

    'fps_start_time': 0.0,
    'fps_counter': 0,

    'stars_rad':    None,
    'stars_colors': None,

    'scatters': {},
    'texts':    {},
    'funcs':    [],
    'time_val': 0.0,

    'record_frames': [],
    'record_fps':    30.0,
    'fixed_dt':      1/30,
    'finished':      False,
    'saving':        False,
}

# ================= 辅助函数 =================
def parse_ra(ra_str):
    parts = re.split(r'h|m|s', str(ra_str).replace(' ', ''))
    h = float(parts[0])
    m = float(parts[1]) if len(parts) > 1 else 0.0
    s = float(parts[2]) if len(parts) > 2 else 0.0
    return h + m/60 + s/3600

def parse_dec(dec_str):
    parts = re.split(r'd|f|m', str(dec_str).replace(' ', ''))
    sign = -1 if parts[0].startswith('-') else 1
    deg  = abs(float(parts[0]))
    m = float(parts[1]) if len(parts) > 1 else 0.0
    s = float(parts[2]) if len(parts) > 2 else 0.0
    return sign * (deg + m/60 + s/3600)

def vmag_to_color_array(vmag_array):
    gray_val = 255.0 / (2.51 ** (vmag_array - 5.0))
    gray_val = np.clip(gray_val, 0, 255)
    norm_gray = gray_val / 255.0
    return np.column_stack((norm_gray, norm_gray, norm_gray))

def calculate_projection(funcs, stars, ra, dec, fov, image_size):
    """image_size 控制投影坐标范围，屏幕传800，视频传1024"""
    results = {}
    for func in funcs:
        ret = func(stars, fov, image_size, ra, dec)
        results[func.__name__] = ret
    return results

def set_artists_animated(status):
    for s in ctx['scatters'].values():
        s.set_animated(status)
    for t in ctx['texts'].values():
        t.set_animated(status)

def draw_current_view():
    """屏幕渲染：使用 IMAGE_SIZE=800"""
    results = calculate_projection(ctx['funcs'], ctx['stars_rad'],
                                   ctx['ra'], ctx['dec'], ctx['fov'], IMAGE_SIZE)
    artists = []
    for func_name, v in results.items():
        if v.shape[0] > 0:
            ctx['scatters'][func_name].set_offsets(v[:, 1:3])
            indices = v[:, 0].astype(int)
            ctx['scatters'][func_name].set_facecolors(ctx['stars_colors'][indices])
            ctx['scatters'][func_name].set_edgecolors('none')
        else:
            ctx['scatters'][func_name].set_offsets(np.empty((0, 2)))

        status_str = ("SAVING..."  if ctx['saving']   else
                      "FINISHED"   if ctx['finished']  else
                      "PAUSED"     if ctx['is_paused'] else "RUNNING")
        if ctx['anim'] is None and not ctx['is_paused'] and not ctx['finished']:
            status_str = "READY"

        total_frames = int(round(ctx['time_val'] * ctx['record_fps']))
        info = (f"[{status_str}]\n"
                f"T: {ctx['sim_time']:.2f}/{ctx['time_val']}s\n"
                f"RA:  {np.rad2deg(ctx['ra']):.4f}\n"
                f"DEC: {np.rad2deg(ctx['dec']):.4f}\n"
                f"FOV: {np.rad2deg(ctx['fov']):.4f}\n"
                f"Frames: {len(ctx['record_frames'])}/{total_frames}\n"
                f"Video: {VIDEO_SIZE}x{VIDEO_SIZE}")
        ctx['texts'][func_name].set_text(info)

        artists.append(ctx['scatters'][func_name])
        artists.append(ctx['texts'][func_name])
    return artists

def anim_update(frame):
    now = time.time()
    ctx['fps_counter'] += 1
    if now - ctx['fps_start_time'] >= 1.0:
        print(f"Real FPS: {ctx['fps_counter']:3d}  |  "
              f"Recorded: {len(ctx['record_frames'])} frames  |  "
              f"SimTime: {ctx['sim_time']:.2f}s")
        ctx['fps_counter'] = 0
        ctx['fps_start_time'] = now

    if ctx['is_paused']:
        return ([ctx['scatters'][n] for n in ctx['scatters']] +
                [ctx['texts'][n]    for n in ctx['texts']])

    dt = ctx['fixed_dt']
    ctx['sim_time'] += dt

    total_frames = int(round(ctx['time_val'] * ctx['record_fps']))

    # 结束判定
    if len(ctx['record_frames']) >= total_frames:
        if ctx['anim']:
            ctx['anim'].event_source.stop()
        ctx['finished'] = True
        set_artists_animated(False)
        draw_current_view()
        btn_save.set_active(True)
        btn_save.label.set_text("Save MP4")
        btn_save.label.set_color('white')
        btn_save.ax.set_facecolor('#1a4a1a')
        plt.draw()
        print(f"Finished. frames={len(ctx['record_frames'])}, "
              f"duration={len(ctx['record_frames'])/ctx['record_fps']:.2f}s, "
              f"video={VIDEO_SIZE}x{VIDEO_SIZE}")
        return []

    # 物理运动
    ctx['ra']  = (ctx['ra'] + ctx['w_ra'] * dt) % (2 * np.pi)
    new_dec    = ctx['dec'] + ctx['w_dec'] * dt
    ctx['dec'] = np.clip(new_dec, -np.pi/2, np.pi/2)

    # 记录帧状态（只记录 ra/dec/fov，渲染时再按 VIDEO_SIZE 投影）
    ctx['record_frames'].append((ctx['ra'], ctx['dec'], ctx['fov']))

    artists = draw_current_view()
    ctx['frame'] += 1
    return artists

# ================= 离屏渲染（VIDEO_SIZE=1024）=================
def render_frame_to_rgb(ra, dec, fov):
    """离屏渲染：使用 VIDEO_SIZE=1024，坐标范围自动扩展到1024"""
    off_fig  = render_frame_to_rgb._fig
    off_scat = render_frame_to_rgb._scat

    # 关键：传入 VIDEO_SIZE，投影坐标范围变为 0~1024
    results = calculate_projection(ctx['funcs'], ctx['stars_rad'],
                                   ra, dec, fov, VIDEO_SIZE)
    for func_name, v in results.items():
        if v.shape[0] > 0:
            off_scat.set_offsets(v[:, 1:3])
            indices = v[:, 0].astype(int)
            off_scat.set_facecolors(ctx['stars_colors'][indices])
            off_scat.set_edgecolors('none')
        else:
            off_scat.set_offsets(np.empty((0, 2)))

    off_fig.canvas.draw()
    buf = np.frombuffer(off_fig.canvas.tostring_rgb(), dtype=np.uint8)
    return buf.reshape(VIDEO_SIZE, VIDEO_SIZE, 3)

def _init_offscreen():
    """离屏 figure 尺寸为 VIDEO_SIZE×VIDEO_SIZE 像素"""
    DPI     = plt.rcParams['figure.dpi']
    off_fig = plt.figure(figsize=(VIDEO_SIZE/DPI, VIDEO_SIZE/DPI),
                         dpi=DPI, facecolor='black')
    off_ax  = off_fig.add_axes([0, 0, 1, 1], facecolor='black')
    # 坐标轴范围匹配 VIDEO_SIZE
    off_ax.set_xlim(0, VIDEO_SIZE)
    off_ax.set_ylim(VIDEO_SIZE, 0)
    off_ax.set_aspect('equal')
    off_ax.axis('off')
    # 星点大小按比例放大：VIDEO_SIZE/IMAGE_SIZE = 1024/800 = 1.28
    dot_scale = (VIDEO_SIZE / IMAGE_SIZE) ** 2   # 面积等比，s 是面积单位
    off_scat = off_ax.scatter([], [], s=3.0 * dot_scale, c='white',
                              alpha=1.0, edgecolors='none')
    render_frame_to_rgb._fig  = off_fig
    render_frame_to_rgb._ax   = off_ax
    render_frame_to_rgb._scat = off_scat
    plt.close(off_fig)

# ================= 保存 MP4 =================
def save_mp4_thread(filepath, fps):
    try:
        import cv2
        _save_with_opencv(filepath, fps)
    except ImportError:
        try:
            import imageio
            _save_with_imageio(filepath, fps)
        except ImportError:
            _save_with_matplotlib(filepath, fps)

def _save_with_opencv(filepath, fps):
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    # VideoWriter 尺寸改为 VIDEO_SIZE
    writer = cv2.VideoWriter(filepath, fourcc, fps, (VIDEO_SIZE, VIDEO_SIZE))
    total  = len(ctx['record_frames'])
    for i, (ra, dec, fov) in enumerate(ctx['record_frames']):
        bgr = cv2.cvtColor(render_frame_to_rgb(ra, dec, fov), cv2.COLOR_RGB2BGR)
        writer.write(bgr)
        if i % max(1, total//20) == 0:
            print(f"  Encoding {i}/{total} ({100*i//total}%)")
    writer.release()
    _on_save_done(filepath)

def _save_with_imageio(filepath, fps):
    import imageio
    writer = imageio.get_writer(filepath, fps=fps, codec='libx264',
                                quality=8, pixelformat='yuv420p')
    total  = len(ctx['record_frames'])
    for i, (ra, dec, fov) in enumerate(ctx['record_frames']):
        writer.append_data(render_frame_to_rgb(ra, dec, fov))
        if i % max(1, total//20) == 0:
            print(f"  Encoding {i}/{total} ({100*i//total}%)")
    writer.close()
    _on_save_done(filepath)

def _save_with_matplotlib(filepath, fps):
    import matplotlib.animation as manim
    DPI     = plt.rcParams['figure.dpi']
    tmp_fig = plt.figure(figsize=(VIDEO_SIZE/DPI, VIDEO_SIZE/DPI),
                         dpi=DPI, facecolor='black')
    tmp_ax  = tmp_fig.add_axes([0, 0, 1, 1], facecolor='black')
    tmp_ax.set_xlim(0, VIDEO_SIZE)
    tmp_ax.set_ylim(VIDEO_SIZE, 0)
    tmp_ax.set_aspect('equal')
    tmp_ax.axis('off')
    dot_scale = (VIDEO_SIZE / IMAGE_SIZE) ** 2
    tmp_scat = tmp_ax.scatter([], [], s=3.0 * dot_scale, c='white',
                              alpha=1.0, edgecolors='none')
    writer = manim.FFMpegWriter(fps=fps, bitrate=4000,
                                extra_args=['-pix_fmt', 'yuv420p'])
    total = len(ctx['record_frames'])
    with writer.saving(tmp_fig, filepath, dpi=DPI):
        for i, (ra, dec, fov) in enumerate(ctx['record_frames']):
            results = calculate_projection(ctx['funcs'], ctx['stars_rad'],
                                           ra, dec, fov, VIDEO_SIZE)
            for fn, v in results.items():
                if v.shape[0] > 0:
                    tmp_scat.set_offsets(v[:, 1:3])
                    tmp_scat.set_facecolors(
                        ctx['stars_colors'][v[:, 0].astype(int)])
                    tmp_scat.set_edgecolors('none')
                else:
                    tmp_scat.set_offsets(np.empty((0, 2)))
            writer.grab_frame()
            if i % max(1, total//20) == 0:
                print(f"  Encoding {i}/{total} ({100*i//total}%)")
    plt.close(tmp_fig)
    _on_save_done(filepath)

def _on_save_done(filepath):
    ctx['saving'] = False
    actual_dur = len(ctx['record_frames']) / ctx['record_fps']
    print(f"? Saved: {filepath}  "
          f"({len(ctx['record_frames'])} frames, {actual_dur:.2f}s, "
          f"{VIDEO_SIZE}x{VIDEO_SIZE})")
    btn_save.label.set_text("Saved ?")
    btn_save.label.set_color('lime')
    btn_save.ax.set_facecolor('#0a2a0a')
    draw_current_view()
    fig.canvas.draw_idle()

# ================= 主程序 =================
if __name__ == "__main__":
    # 1. 读取数据
    if not os.path.exists(INPUT_FILE):
        print(f"[WARN] {INPUT_FILE} not found. Using random data.")
        N_STARS     = 500
        stars_pos   = np.random.rand(N_STARS, 2)
        stars_pos[:, 0] *= 360
        stars_pos[:, 1]  = (stars_pos[:, 1] - 0.5) * 180
        ctx['stars_rad']    = np.deg2rad(stars_pos)
        ctx['stars_colors'] = vmag_to_color_array(np.random.uniform(-1, 8, N_STARS))
    else:
        df       = pd.read_excel(INPUT_FILE, header=0)
        ra_vals  = df.iloc[:, 1].astype(str).str.replace(' ', '')
        dec_vals = df.iloc[:, 2].astype(str).str.replace(' ', '')
        ra       = ra_vals.apply(parse_ra) * 15
        dec      = dec_vals.apply(parse_dec)
        ctx['stars_rad']    = np.deg2rad(np.stack([ra, dec], axis=1))
        raw_mag             = pd.to_numeric(df.iloc[:, 3], errors='coerce').fillna(6.0).values
        ctx['stars_colors'] = vmag_to_color_array(raw_mag)

    # 2. 初始参数
    rand_idx        = np.random.choice(len(ctx['stars_rad']), 1)[0]
    _star           = ctx['stars_rad'][rand_idx]
    default_ra_str  = f"{np.rad2deg(_star[0]):.2f}"
    default_dec_str = f"{np.rad2deg(_star[1]):.2f}"
    ctx['ra']       = _star[0]
    ctx['dec']      = _star[1]
    ctx['fov']      = np.deg2rad(float(DEFAULT_FOV))

    # 3. 离屏 figure（VIDEO_SIZE=1024）
    _init_offscreen()

    # 4. 主 figure（IMAGE_SIZE=800）
    DPI            = plt.rcParams['figure.dpi']
    PANEL_WIDTH_PX = 290
    fig_width_px   = IMAGE_SIZE + PANEL_WIDTH_PX
    fig_height_px  = IMAGE_SIZE
    fig = plt.figure(figsize=(fig_width_px/DPI, fig_height_px/DPI),
                     dpi=DPI, facecolor='#1a1a1a')

    star_w     = IMAGE_SIZE / fig_width_px
    ctx['funcs'] = [project_stars]
    axes = [fig.add_axes([0.0, 0.0, star_w, 1.0]) for _ in ctx['funcs']]

    for i, func in enumerate(ctx['funcs']):
        name = func.__name__
        ax   = axes[i]
        ax.set_facecolor('black')
        scat = ax.scatter([], [], s=3.0, c='white', alpha=1.0,
                          edgecolors='none', animated=False)
        ctx['scatters'][name] = scat
        ax.set_title(f"Dynamic Star Map  [display {IMAGE_SIZE}px | video {VIDEO_SIZE}px]",
                     color='#aaaaaa', fontsize=9, pad=4)
        ax.set_xlim(0, IMAGE_SIZE)
        ax.set_ylim(IMAGE_SIZE, 0)
        ax.set_aspect('equal')
        ax.tick_params(colors='#444444')
        for spine in ax.spines.values():
            spine.set_edgecolor('#333333')
        txt = ax.text(0.02, 0.97, "", transform=ax.transAxes,
                      color='lime', fontsize=8.5, verticalalignment='top',
                      animated=False, fontfamily='monospace')
        ctx['texts'][name] = txt

    draw_current_view()

    # 5. 控件面板
    p_l = (IMAGE_SIZE + 12) / fig_width_px
    c_w = (PANEL_WIDTH_PX - 24) / fig_width_px
    c_h = 28 / fig_height_px
    gap = 46 / fig_height_px

    def rb(row):
        return 1.0 - 18/fig_height_px - c_h - row * gap

    ax_fov  = fig.add_axes([p_l, rb(0), c_w, c_h])
    tb_fov  = TextBox(ax_fov,  'FOV(deg):', initial=DEFAULT_FOV)
    ax_fps  = fig.add_axes([p_l, rb(1), c_w, c_h])
    tb_fps  = TextBox(ax_fps,  'FPS:',      initial=DEFAULT_FPS)
    ax_time = fig.add_axes([p_l, rb(2), c_w, c_h])
    tb_time = TextBox(ax_time, 'Time(s):',  initial=DEFAULT_TIME)
    ax_ra   = fig.add_axes([p_l, rb(3), c_w, c_h])
    tb_ra_init  = TextBox(ax_ra,  'Init RA:',  initial=default_ra_str)
    ax_dec  = fig.add_axes([p_l, rb(4), c_w, c_h])
    tb_dec_init = TextBox(ax_dec, 'Init Dec:', initial=default_dec_str)
    ax_wx   = fig.add_axes([p_l, rb(5), c_w, c_h])
    tb_wx   = TextBox(ax_wx,  'wX(d/s):',  initial=DEFAULT_WX)
    ax_wy   = fig.add_axes([p_l, rb(6), c_w, c_h])
    tb_wy   = TextBox(ax_wy,  'wY(d/s):',  initial=DEFAULT_WY)

    btn_h_fig = 36 / fig_height_px
    btn_gap   =  8 / fig_height_px
    half_w    = (c_w - 4/fig_width_px) / 2

    def bb(idx):
        return 14/fig_height_px + idx * (btn_h_fig + btn_gap)

    ax_start    = fig.add_axes([p_l,                              bb(3), c_w,    btn_h_fig])
    ax_pause    = fig.add_axes([p_l,                              bb(2), c_w,    btn_h_fig])
    ax_zoom_in  = fig.add_axes([p_l,                              bb(1), half_w, btn_h_fig])
    ax_zoom_out = fig.add_axes([p_l + half_w + 4/fig_width_px,   bb(1), half_w, btn_h_fig])
    ax_save     = fig.add_axes([p_l,                              bb(0), c_w,    btn_h_fig])

    btn_start    = Button(ax_start,    'Start / Reset', hovercolor='0.3')
    btn_pause    = Button(ax_pause,    'Pause',         hovercolor='0.3')
    btn_zoom_in  = Button(ax_zoom_in,  'Zoom +',        hovercolor='0.3')
    btn_zoom_out = Button(ax_zoom_out, 'Zoom -',        hovercolor='0.3')
    btn_save     = Button(ax_save,     f'Save MP4 {VIDEO_SIZE}px (run first)',
                          hovercolor='#2a5a2a', color='#111111')
    btn_save.set_active(False)
    btn_save.label.set_color('#555555')
    btn_save.label.set_fontsize(8)

    # 事件处理
    def on_start(event):
        if ctx['anim'] is not None:
            ctx['anim'].event_source.stop()
        try:
            fov_val      = float(tb_fov.text)
            fps_val      = float(tb_fps.text)
            time_val     = float(tb_time.text)
            wx_val       = float(tb_wx.text)
            wy_val       = float(tb_wy.text)
            init_ra_val  = float(tb_ra_init.text)
            init_dec_val = float(tb_dec_init.text)
        except ValueError:
            print("参数错误")
            return

        ctx['ra']          = np.deg2rad(init_ra_val)
        ctx['dec']         = np.deg2rad(init_dec_val)
        ctx['fov']         = np.deg2rad(fov_val)
        ctx['frame']       = 0
        ctx['time_val']    = time_val
        ctx['sim_time']    = 0.0
        ctx['w_ra']        = np.deg2rad(wx_val)
        ctx['w_dec']       = np.deg2rad(wy_val)
        ctx['is_paused']   = False
        ctx['finished']    = False
        ctx['saving']      = False
        ctx['record_frames'] = []
        ctx['record_fps']    = fps_val
        ctx['fixed_dt']      = 1.0 / fps_val
        ctx['last_wall_time'] = time.time()
        ctx['fps_counter']    = 0
        ctx['fps_start_time'] = time.time()

        btn_pause.label.set_text("Pause")
        btn_save.set_active(False)
        btn_save.label.set_text(f"Save MP4 {VIDEO_SIZE}px (run first)")
        btn_save.label.set_color('#555555')
        btn_save.ax.set_facecolor('#111111')

        total_frames = int(round(time_val * fps_val))
        print(f"Start | FPS={fps_val} | Duration={time_val}s | "
              f"Target frames={total_frames} | "
              f"Display={IMAGE_SIZE}px | Video={VIDEO_SIZE}px")

        set_artists_animated(True)
        ctx['anim'] = animation.FuncAnimation(
            fig, anim_update,
            interval=1000/fps_val,
            blit=True,
            cache_frame_data=False
        )
        plt.draw()

    def on_pause(event):
        if ctx['anim'] is None: return
        ctx['is_paused'] = not ctx['is_paused']
        if ctx['is_paused']:
            ctx['anim'].event_source.stop()
            btn_pause.label.set_text("Resume")
            set_artists_animated(False)
            draw_current_view()
            plt.draw()
        else:
            ctx['last_wall_time'] = time.time()
            ctx['fps_start_time'] = time.time()
            btn_pause.label.set_text("Pause")
            set_artists_animated(True)
            ctx['anim'].event_source.start()

    def change_zoom(factor):
        new_fov_deg = np.clip(np.rad2deg(ctx['fov']) * factor, 0.1, 170)
        ctx['fov'] = np.deg2rad(new_fov_deg)
        tb_fov.set_val(f"{new_fov_deg:.2f}")
        draw_current_view()
        if ctx['is_paused'] or ctx['anim'] is None:
            plt.draw()

    def on_zoom_in(event):  change_zoom(0.8)
    def on_zoom_out(event): change_zoom(1.25)

    def on_save(event):
        if not ctx['finished'] or ctx['saving']: return
        if len(ctx['record_frames']) == 0:
            print("[WARN] No frames recorded.")
            return
        ctx['saving'] = True
        btn_save.label.set_text("Saving...")
        btn_save.label.set_color('yellow')
        btn_save.ax.set_facecolor('#2a2a00')
        draw_current_view()
        plt.draw()

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filepath  = f"starmap_{VIDEO_SIZE}px_{timestamp}.mp4"
        print(f"Saving {len(ctx['record_frames'])} frames → {filepath} "
              f"({VIDEO_SIZE}x{VIDEO_SIZE})")
        threading.Thread(target=save_mp4_thread,
                         args=(filepath, ctx['record_fps']),
                         daemon=True).start()

    btn_start.on_clicked(on_start)
    btn_pause.on_clicked(on_pause)
    btn_zoom_in.on_clicked(on_zoom_in)
    btn_zoom_out.on_clicked(on_zoom_out)
    btn_save.on_clicked(on_save)

    plt.show()
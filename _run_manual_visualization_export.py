from datetime import datetime
import run_detailed_notebook_all_frames_check as rd

full = 'vid_2550801L_000016303_1749185462842.mp4_snapshot_00.55.351'
empty = 'vid_2550801L_000008637_1751373480488.mp4_snapshot_00.20.323'
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
out_dir = rd.BATCH_OUTPUT_ROOT / f'_manual_visualization_{ts}'
out_dir.mkdir(parents=True, exist_ok=True)

marker = rd.PROJECT_ROOT / '_last_manual_visualization_outdir.txt'
marker.write_text(str(out_dir), encoding='utf-8')

print('OUT_DIR_START', out_dir)
source_cells = rd.load_source_code_cells(rd.SOURCE_NOTEBOOK)
ns = rd.execute_source_cells(
    source_cells=source_cells,
    output_dir=out_dir,
    full_frame_override=full,
    empty_frame_override=empty,
    max_cell_index=10,
)

htmls = sorted(out_dir.glob('depth_locked_3d_*.html'))
print('OUT_DIR', out_dir)
print('FULL_FRAME_USED', ns.get('FULL_FRAME'))
print('EMPTY_FRAME_USED', ns.get('EMPTY_FRAME'))
print('METHOD_FOR_VIEW_USED', ns.get('METHOD_FOR_VIEW'))
print('HTML_COUNT', len(htmls))
for p in htmls:
    print('HTML', p)
print('MARKER', marker)

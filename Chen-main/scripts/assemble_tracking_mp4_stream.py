import imageio.v2 as imageio
import glob, os

pngs = sorted(glob.glob(os.path.join('output','animations','t_step_*.png')))
if len(pngs) == 0:
    print('No frames found')
else:
    out = os.path.join('output','animations','tracking_imageio_stream.mp4')
    with imageio.get_writer(out, fps=10) as writer:
        for i, p in enumerate(pngs, start=1):
            try:
                img = imageio.imread(p)
                writer.append_data(img)
                if i % 20 == 0:
                    print(f'appended {i}/{len(pngs)}')
            except Exception as e:
                print('Failed reading', p, '->', e)
    print('Wrote', out)

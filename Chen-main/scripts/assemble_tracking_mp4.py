import imageio, glob, os

pngs = sorted(glob.glob(os.path.join('output','animations','t_step_*.png')))
if len(pngs) > 0:
    imgs = [imageio.imread(p) for p in pngs]
    out = os.path.join('output','animations','tracking_imageio_fixed.mp4')
    imageio.mimwrite(out, imgs, fps=10)
    print('Wrote', out)
else:
    print('No frames found')

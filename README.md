# SwayTrack

Markerless mobile posturography in the browser. SwayTrack tracks a centre-of-mass proxy from deep-learning human pose estimation (MediaPipe Pose Landmarker), records a fixed-duration quiet-stance trial, and computes standard stabilometric measures with a live statokinesigram — the companion tool to the paper *Markerless Postural Sway Analysis for Mobile Posturography Using Deep Learning–Based Human Pose Estimation*. All processing runs on-device; no video leaves the phone.

## What it measures

1. **Centre-of-mass proxy.** The mid-hip point (mean of the left and right hip landmarks) is tracked each frame as a CoM surrogate and smoothed with an exponential moving average.
2. **Scale calibration.** During the pre-trial countdown the app captures the nose-to-ankle pixel height while the participant stands still and, using the entered stature and an anthropometric ratio (nose height ≈ 0.936 × stature), converts sway from pixels to millimetres.
3. **Trial.** A 10/30/60 s trial records the mean-centred CoM trajectory. Standard conditions are provided: feet-together eyes-open, feet-together eyes-closed, tandem (heel-to-toe) and single-leg.
4. **Stabilometrics.** On the mean-centred trajectory the app computes sway path length, mean sway velocity, mediolateral (ML) and anteroposterior (AP) RMS, the 95% confidence-ellipse area (χ²₍₀.₉₅,₂₎ = 5.991 on the trajectory covariance) and a mean sway frequency. The **Romberg quotient** (eyes-closed area ÷ eyes-open area) is computed automatically once both feet-together trials exist.
5. **Stability score.** A 0–100 index, `100·exp(−(v/vRef + A/aRef))`, decreasing with sway velocity `v` and ellipse area `A`. It is a relative index for self-screening, not a clinical threshold. Reference constants are exposed in the `CFG` object in `app.js`.

## Publish on GitHub Pages

1. Create a repository (e.g. `swaytrack`) and push these files to the root of `main`.
2. **Settings → Pages → Deploy from a branch → `main` / `(root)` → Save**.
3. The app goes live at `https://<username>.github.io/swaytrack/`. HTTPS (which Pages provides) is required for camera access. On a phone, open the URL, allow the camera, and use "Add to Home Screen" to install.

## Recommended recording setup

- Front-on camera, whole body in frame, roughly 2.5 m away, phone fixed on a tripod at about hip height.
- Even lighting, plain background, one person in frame.
- Enter the participant's stature before the trial; hold the stance still through the 3 s countdown so the scale locks on a stable pixel height.

## Files

| File | Purpose |
|---|---|
| `index.html` | UI shell |
| `style.css` | Instrument/oscilloscope styling; accent follows the selected condition |
| `app.js` | Pose pipeline, calibration, trial timing, stabilometrics, statokinesigram |
| `manifest.json`, `sw.js`, `icon-*.png`, `apple-touch-icon.png`, `favicon.png` | PWA install + offline shell |
| `logo.svg` | Source logo |

## Important limitations

- **Single-camera, image-plane measurement.** ML sway (horizontal) is captured directly; the vertical axis is an AP *proxy*, since true anteroposterior sway (toward/away from a frontal camera) is not observable from one view. For AP-focused work, record side-on, where the horizontal axis then captures AP. This is an inherent constraint of monocular markerless posturography.
- **CoM proxy.** The mid-hip is a surrogate for whole-body CoM and for the centre of pressure measured by a force plate; absolute values will differ from force-plate posturography and should be validated before quantitative comparison.
- **Not a medical device.** SwayTrack is a research and self-screening tool and does not diagnose. The `pose_landmarker_full` model is used for accuracy; switch to `heavy` for offline analysis or `lite` for low-end phones by changing `modelAssetPath` in `app.js`.

# CCTV benchmark clips (Bilkent VisiFire sample clips)

Source: http://signal.ee.bilkent.edu.tr/VisiFire/Demo/SampleClips.html (Toreyin et al., Bilkent University).
Publicly posted research sample clips; check terms with the authors before any use beyond this POC.

Ground truth in `eval/manifest_cctv.csv` was annotated by eye from contact sheets (`sheets/`),
to roughly 1 s: `event_start_sec` = first frame where smoke/flame is visible.
Same-camera calibration/test pairs: fence, emptyroom, backyard.
Excluded: UltimateChase.com clips (news footage, not CCTV), TunnelAccident1/3 (crash dust, ambiguous).

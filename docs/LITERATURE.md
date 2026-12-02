# References

The minimum-cut density application to snow follows Hagenmuller et al. (2014).
Graph-edge area weights follow Boykov and Kolmogorov and the spherical discretisation of
Daněk and Matula. Hagenmuller et al. (2014) state that they used the 13-direction scheme of
Daněk and Matula (2011), which is the DGCI paper listed below as 2011b; its normalisation and
rounding are not published, and a maximal deviation of about 10 % from the true area is quoted.
They solved the maximum flow with the algorithm of Delong and Boykov (2008). The solver here
uses Boykov–Kolmogorov maximum flow with capacity scaling; canonical cut selection follows
Picard and Queyranne.

Definitions are in [Method](METHOD.md); CT dataset sources and licences are in
[data/](../data/README.md).

- Ballard, G. E. H., Feldt, E. D. (1966). A theoretical consideration of the strength of snow.
  *J. Glaciol.* 6(43), 159–170. doi:10.3189/S0022143000019146

- Ballard, G. E. H., McGaw, R. W. (1965). A theory of snow failure. Research Report 137, U.S. Cold
  Regions Research and Engineering Laboratory, Hanover, NH. The "effective porosity on the
  failure surface".

- Bernard, A., Hagenmuller, P., Montagnat, M., Chambon, G. (2023). Disentangling creep and
  isothermal metamorphism during snow settlement with X-ray tomography. *J. Glaciol.* 69(276),
  899–910. doi:10.1017/jog.2022.109

- Boykov, Y., Kolmogorov, V. (2003). Computing geodesics and minimal surfaces via graph cuts.
  *ICCV 2003*, 26–33. doi:10.1109/ICCV.2003.1238310

- Boykov, Y., Kolmogorov, V. (2004). An experimental comparison of min-cut/max-flow algorithms
  for energy minimization in vision. *IEEE TPAMI* 26(9), 1124–1137. doi:10.1109/TPAMI.2004.60

- Daněk, O., Matula, P. (2010). Graph cuts and approximation of the Euclidean metric on
  anisotropic grids. *VISAPP 2010*, vol. 2, 68–73. doi:10.5220/0002833000680073

- Daněk, O., Matula, P. (2011a). On Euclidean metric approximation via graph cuts. In *Computer
  Vision, Imaging and Computer Graphics. Theory and Applications*, Communications in Computer
  and Information Science, Springer, Berlin, Heidelberg, 125–134.
  doi:10.1007/978-3-642-25382-9_9

- Daněk, O., Matula, P. (2011b). An improved Riemannian metric approximation for graph cuts.
  *DGCI 2011*, LNCS 6607, 71–82. doi:10.1007/978-3-642-19867-0_6. Cited by Hagenmuller et al.
  (2014) as "Danek and Matula (2011)", for the 13-direction weights.

- Delong, A., Boykov, Y. (2008). A scalable graph-cut algorithm for N-D grids. *IEEE Conference
  on Computer Vision and Pattern Recognition*, 1–8. doi:10.1109/CVPR.2008.4587464. The maximum-flow
  algorithm used by Hagenmuller et al. (2014).

- Ford, L. R., Fulkerson, D. R. (1956). Maximal flow through a network. *Can. J. Math.* 8,
  399–404. doi:10.4153/CJM-1956-045-5

- Hagenmuller, P. (2014). Modélisation du comportement mécanique de la neige à partir d'images
  microtomographiques. PhD thesis, Université de Grenoble. HAL tel-01230595. Chapter 7 is the
  submitted version of Hagenmuller et al. (2014).

- Hagenmuller, P., Calonne, N., Chambon, G., Flin, F., Geindreau, C., Naaim, M. (2014).
  Characterization of the snow microstructural bonding system through the minimum cut density.
  *Cold Reg. Sci. Technol.* 108, 72–79. doi:10.1016/j.coldregions.2014.09.002

- Hagenmuller, P., Chambon, G., Lesaffre, B., Flin, F., Naaim, M. (2013). Energy-based binary
  segmentation of snow microtomographic images. *J. Glaciol.* 59, 859–873.
  doi:10.3189/2013JoG13J035. Cited by Hagenmuller et al. (2014) for the segmentation of their
  images and for details of the weighting method.

- Juan, O., Boykov, Y. (2007). Capacity scaling for graph cuts in vision. *ICCV 2007*.

- Monteiro, D., Viallon-Galinier, L., Fourteau, K., Dick, O., Hagenmuller, P. (2026).
  Parameterization of the snow fracture energy to model the onset of crack propagation in
  snowpack models. *The Cryosphere* 20(8), 4515–4536. doi:10.5194/tc-20-4515-2026

- Picard, J.-C., Queyranne, M. (1980). On the structure of all minimum cuts in a network and
  applications. *Mathematical Programming Study* 13, 8–16. doi:10.1007/BFb0120902

- Schöttner, J., Zeller-Plumhoff, B., Hagenmuller, P., Weißgraeber, P., Rosendahl, P. L.,
  Löwe, H., Schweizer, J., van Herwijnen, A. (2026). The influence of snow microstructure on
  the compressive mechanical properties of weak snowpack layers. *Acta Materialia* 302,
  121657. doi:10.1016/j.actamat.2025.121657

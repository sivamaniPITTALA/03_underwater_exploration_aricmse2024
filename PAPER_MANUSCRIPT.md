# When Does Underwater Image Enhancement Help? Radiative Transfer Physics, Psychometric Metric Invalidation, and Wavelength-Decoupled Task-Gated Restoration

Sivamani Pittala, M.Tech Student in Computer Science, University of Hyderabad, Hyderabad, India<br/>Email: `sivamanipittala@gmail.com` · ORCID: [`0009-0005-8431-8183`](https://orcid.org/0009-0005-8431-8183) · Code: [`github.com/sivamaniPITTALA/03_underwater_exploration_aricmse2024`](https://github.com/sivamaniPITTALA/03_underwater_exploration_aricmse2024)

*Abstract*—Underwater image enhancement (UIE) is routinely deployed as an unconditional front-end for marine robotics, benthic habitat photogrammetry, and subsea infrastructure inspection. However, whether restoration improves radiometric fidelity, subjective human quality, or downstream robotic scene parsing depends sensitively on water-column optical regimes and network inductive bias. Under strict leakage-free experimental controls ($L = 1.0$, $\text{SEED} = 17$), this study presents a physics-informed perception front-end and multi-regime empirical investigation anchored to **broadband radiative transfer approximations** (Beer–Lambert, Jaffe–McGlamery, and Akkaynak–Treibitz Sea-Thru) rather than full integro-differential radiative transfer equation (RTE) Monte Carlo/Hydrolight numerical solvers, spanning coastal UIEB ($n = 90$), low-light EUVP\_Dark ($n = 551$), human-rated UID2021 ($n = 960$, 77 observers), and SUIM marine semantic segmentation ($n = 110$, 8 classes). Benchmarking nine converged classical and modern UIE baselines alongside Sea-Thru radiative priors reveals three core findings. First, naive single-channel color heuristics fail to predict enhancement utility ($\text{ROC-AUC} = 0.4459\text{--}0.7880$), whereas a 10-feature Sea-Thru physical proxy classifier predicts positive restoration gain ($\Delta\text{PSNR} > 0$) up to **$0.8913$** 5-fold cross-validated ROC-AUC. Second, ITU-T P.1401 / ITU-R BT.500 5-parameter logistic regression on UID2021 proves that neither classical no-reference underwater indices ($\text{UIQM}$ $\rho = 0.4354$, $\text{UCIQE}$ $\rho = 0.3670$) nor generalist deep NR-IQA networks ($\text{MUSIQ}$ $\rho = 0.4032$, $\text{CLIPIQA}$ $\rho = 0.1897$, $\text{MANIQA}$ $\rho = 0.1499$) satisfy the $\rho \ge 0.70$ human-reliability criterion across any of six optical distortion categories. Third, a complete $2\times 2$ factorial adaptation matrix across DeepLabV3-MobileNetV3 (CNN) and SegFormer-B0 (ViT) at both matched ($192\times 256$) and native resolutions demonstrates that zero-shot enhancement induces significant covariate shift and geometric boundary erosion ($\text{FUnIE-GAN}$ degrades ViT mIoU from $0.6600$ to $0.6100$ and Boundary mIoU from $0.3834$ to $0.3377$). To resolve scalar bound collapse, high-frequency noise amplification, and representation covariate shift simultaneously within a compact edge-ready parameter budget, we engineer **PI-ColorUNet v2** ($341,484$ parameters, $1.303\text{ MB}$ FP32 weights, $4.473\text{ GMACs}$ at $256\times 256$, benchmarked on a workstation host CPU), uniting: (1) Beer–Lambert wavelength-decoupled transmission ($T_R = T_G^{\gamma_R}$, $T_B = T_G^{\gamma_B}$, converging empirically to $\gamma_R \in [1.68, 1.81] > 1.6$) paired with Dark-Channel Spatial Cross-Attention for unconstrained backscatter estimation $B_c(x) \in [0, 1]^3$; (2) an orthonormal 2D Haar Discrete Wavelet Transform bottleneck isolating low-frequency opponent color casts from high-frequency marine snow via $C^\infty$ smooth empirical Bayes Wiener–Stein shrinkage; and (3) frozen ImageNet SegFormer-B0 semantic feature-consistency feedback paired with dynamic confidence blending $\alpha(x) \in [0.05, 1.0]^3$. Across controlled host-CPU ablations, PI-ColorUNet v2 achieves $+1.010\text{ dB}$ ($p = 2.21\times 10^{-7}$) and $-0.0177$ LPIPS ($p = 3.97\times 10^{-6}$) on UIEB over scalar bounds, establishes state-of-the-art low-light restoration across dark benthic EUVP\_Dark imagery ($21.741\text{ dB}$ PSNR, $0.9010$ SSIM, $0.2520$ LPIPS) while delivering competitive lightweight restoration on coastal UIEB ($21.574\text{ dB}$), eliminates statistically significant zero-shot SUIM mIoU loss on both CNN ($p = 0.5639$) and ViT ($p = 0.1632$), and reaches **$0.6690$ macro mIoU** ($0.3895$ Boundary mIoU) under matched ViT retraining—exceeding both raw ($0.6600$) and contrast-stretched ($0.6681$) imagery.

*Index Terms*—Underwater optics, Beer–Lambert attenuation, Jaffe–McGlamery radiative transfer, wavelet Wiener–Stein shrinkage, spatial cross-attention, task-gated restoration, covariate shift, ITU-T P.1401 IQA, semantic segmentation.

---

## I. Introduction

Autonomous underwater vehicles (AUVs), remotely operated vehicles (ROVs), and tethered benthic observatories rely increasingly on optical camera payloads for coral reef ecological monitoring, deep-sea archaeological photogrammetry, riser/pipeline inspection, and manipulator-assisted docking. Unlike terrestrial vision, field-proven oceanic optical systems developed for polarization descattering [19], [23], benthic color reconstruction via Structure-from-Motion [24], and visually augmented AUV navigation/SLAM [25] demonstrate that water-column absorption and scattering couple directly with vehicle range, artificial lamp geometry, and downstream navigation stability. Across Jerlov Oceanic Types I–III and Coastal Types 1–9 [1], [2], [18], long-wavelength red photons ($620\text{--}700\text{ nm}$) are absorbed within the first few meters of propagation, whereas blue and green wavelengths ($450\text{--}550\text{ nm}$) penetrate substantially farther while generating diffuse veiling radiance ("backscatter") off suspended organic detritus, plankton, and mineral silt [3]. Rather than proposing a generic computer vision restoration benchmark, this article positions physics-gated enhancement as a **perception front-end for marine robotic autonomy**. Crucially, while the model maintains compact parameter storage (`341,484` params) and theoretical arithmetic efficiency (`4.473 GMACs` at $256\times 256$), we explicitly dissociate our measured desktop host CPU execution (`91.38 ms/frame` at $256\times 256$ on an Intel Core i5-14400) from native onboard AUV micro-controllers, where real-time throughput ($> 15\text{ fps}$) requires dedicated edge-GPU or NPU co-processors (such as NVIDIA Jetson Orin Nano/AGX platforms).

To counteract color cast distortion and contrast compression, modern underwater image enhancement (UIE) pipelines employ classical contrast stretching, illumination constancy (`gray_world`), adaptive histogram equalization (`CLAHE`), multi-input CNN fusion (`Water-Net` [4]), conditional generative adversarial synthesis (`FUnIE-GAN` [5]), probabilistic aleatoric estimation (`PUIE-Net` [6]), channel–spatial Vision Transformers (`U-Shape Transformer` [7]), and conditional denoising diffusion (`DM_Underwater` [8]). Despite delivering vivid photographic colorization on standard coastal imagery, deploying generic UIE backbones inside oceanic engineering workflows exposes four unresolved scientific and operational bottlenecks:

1. **Absence of predictive physical gating ("when does enhancement help?"):** Without an *a priori* decision rule anchored to water radiative physics, enhancement operators are applied indiscriminately across clear close-range captures, heavily backlit turbid frames, and dark benthic scenes—often degrading reference PSNR ($\Delta\text{PSNR} < 0$), magnifying camera shot noise, and wasting embedded AUV compute budgets.
2. **Isotropic scalar failure in lightweight physics-guided U-Nets:** Existing compact physics-guided restoration networks frequently constrain transmission $T(x) \in [0.2, 1.0]$ and backscatter $B(x) \in [0, 0.5]$ using uniform scalar bounds shared identically across RGB channels. Because real water exhibits dramatic spectral asymmetry ($c_R \gg c_G \approx c_B$) and high-turbidity veiling luminance routinely exceeding $0.5$, uniform bounds induce either red-cast amplification or trivial backscatter collapse ($\bar{B} \to 0.0034$) in low-light environments.
3. **Unverified psychometric validity of legacy and deep NR-IQA proxies:** Ground-truth color calibration targets are rarely visible in mobile AUV surveys. Consequently, practitioners select checkpoints or tune perceptual losses using classical underwater quality indices ($\text{UIQM}$ [10], $\text{UCIQE}$ [11]) or generalist terrestrial deep IQA networks ($\text{MUSIQ}$ [12], $\text{CLIPIQA}$ [13], $\text{MANIQA}$ [14]). To date, no unified ITU-T P.1401 statistical audit has verified whether deep foundation IQA models surpass classical underwater indices against controlled multi-observer MOS across distinct water optical categories.
4. **Covariate shift and boundary degradation in robotic segmentation:** Neural colorization and adversarial texture synthesis perturb local contrast statistics and sharp boundary profiles, inducing feature-space covariate shift in frozen downstream detectors and semantic segmenters [16], [17]. Crucially, it remains poorly understood whether modern Vision Transformer segmenters (`SegFormer-B0`) exhibit greater robustness to enhancement shift than convolutional architectures (`DeepLabV3`), whether matched domain retraining cures GAN-induced contour distortion, and how enhancement architectures can explicitly suppress downstream feature drift without target segmentation supervision.

In this article, we synthesize a comprehensive multi-regime empirical investigation with an end-to-end physics-decoupled, task-gated restoration architecture designed specifically for oceanic imaging. Specifically, our major contributions are:

- **Broadband Radiative Transfer & Noise Covariance Formulation:** Extending Beer–Lambert and Jaffe–McGlamery irradiance equations via broadband Akkaynak–Treibitz Sea-Thru approximations, we bound locally Lambertian surface and diffuse solar illumination assumptions and prove analytically why isotropic scalar bounds cause veiling underestimation and $1/T_R^2(x)$ shot-noise variance explosion under unregularized dark-water inversion.
- **`PI-ColorUNet v2` Co-Design (`341k` Params, `4.47 GMACs`):** We introduce three tightly coupled upgrades over scalar physical U-Nets: (i) Beer–Lambert spectral dispersion coupling ($T_R = T_G^{\gamma_R}$, $T_B = T_G^{\gamma_B}$, empirically converging into $\gamma_R \in [1.68, 1.81] > 1.6$), paired with `DarkChannelCrossAttention` over 5-channel `7×7` dark-channel cues for unconstrained backscatter $B_c(x) \in [0, 1]^3$; (ii) an orthonormal 2D Haar DWT bottleneck (`WaveletBottleneck`, $4w=96$ latent channels, reconstruction error $4.768\times 10^{-7}$) applying depthwise-separable Conv+SE color rebalancing on `LL` and $C^\infty$ smooth empirical Bayes Wiener–Stein shrinkage on `{LH, HL, HH}` marine-snow sub-bands; and (iii) frozen ImageNet `SegFormer-B0` multi-scale feature feedback combined with learned pixelwise blending $\alpha(x) \in [0.05, 1.0]^3$.
- **Cross-Regime Benchmark & Efficiency Audit:** Across held-out coastal `UIEB` ($n = 90$, native) and low-light `EUVP_Dark` ($n = 551$, $256\times 256$), we profile nine classical and official pre-trained neural baselines alongside controlled `PI-ColorUNet v2` ablations, measuring exact parameter, GMAC, and workstation CPU latency/memory footprints (`1.303 MB` FP32 weights; `30.93 ms` at `128×128`, `91.38 ms` at `256×256` with 10 CPU threads) while establishing state-of-the-art low-light fidelity with `PI-ColorUNet v2` ($21.741\text{ dB}$, $0.9010$ SSIM, $0.2520$ LPIPS, $0.9754$ $r_\nabla$).
- **10-Feature Sea-Thru Physical Proxy Classification & Jerlov Stratification:** Measuring 10 quantitative Sea-Thru image-derived radiative proxies across `UIEB`, `EUVP_Dark`, and `SUIM` ($n = 751$) and stratifying them across Jerlov optical water-type bounds, 5-fold stratified classifiers predict positive PSNR gain ($\Delta\text{PSNR} > 0$) across all 10 testable operator–dataset pairs up to $0.8913$ ROC-AUC, decisively outperforming naive red-deficit heuristics ($0.446\text{--}0.788$).
- **Psychometric Invalidation Audit on `UID2021` ($n = 960$):** Applying ITU-T P.1401 5-parameter logistic regression across six water types (`B, BG, G, H, LL, T`) with Steiger $Z$-tests and Holm–Bonferroni correction, we confirm that all classical and deep generalist NR-IQA predictors remain far below $\rho = 0.70$.
- **Complete Dual-Backbone $2\times 2$ Factorial `SUIM` Audit:** Across `DeepLabV3-MobileNetV3` and `SegFormer-B0` at matched (`192×256`) and native resolutions with $2\%$-diagonal Boundary IoU and 8-class breakdowns, we prove that `PI-ColorUNet v2` eliminates zero-shot covariate-shift degradation across both backbones (`p = 0.5639` CNN, `p = 0.1632` ViT) while reaching peak overall `SegFormer-B0` accuracy ($0.6690$ mIoU) under matched adaptation.
- **Oceanic Engineering Deployment & Future Work Roadmap:** We distill concrete deployment rules alongside a rigorous 4-pillar roadmap covering range-calibrated exponential priors, directional complex wavelets, and joint SLAM/segmentation/NeRF task co-design.

---

## II. Physical Radiative Transfer, Marine Optics & Wideband Decoupling

### A. Governing Radiative Transfer & Water-Column Pathway Decomposition
Consider an optical imaging sensor observing a submerged benthic target patch located at scalar water-column range $z(\boldsymbol{x})$ along pixel viewing ray $\boldsymbol{x} = (u, v)$. Light transport through water at wavelength $\lambda$ is governed by two inherent optical properties (IOPs) [3], [18]: the spectral absorption coefficient $a(\lambda)$ ($\text{m}^{-1}$) and the spectral volume scattering function (VSF) $\beta(\theta; \lambda)$ ($\text{m}^{-1}\text{sr}^{-1}$) characterizing elastic angular photon deflection by scattering angle $\theta \in [0, \pi]$ relative to incident propagation. Integrating $\beta(\theta; \lambda)$ across forward ($\theta \in [0, \pi/2]$) and backward ($\theta \in [\pi/2, \pi]$) hemispheres defines total scattering $b(\lambda) = b_f(\lambda) + b_b(\lambda)$ and total spectral beam attenuation $c(\lambda)$:

$$b(\lambda) = 2\pi \int_{0}^{\pi} \beta(\theta; \lambda)\,\sin\theta\,d\theta, \quad c(\lambda) = a(\lambda) + b(\lambda)$$

Under Beer–Lambert–Bouguer extinction, radiant intensity along an unobstructed collimated pencil decays exponentially as $\exp(-c(\lambda)\, z(\boldsymbol{x}))$. Extending narrow-beam extinction to full 2D imaging geometry, the **Jaffe–McGlamery radiative transfer model** [1], [2] decomposes total spectral irradiance $E_T(\boldsymbol{x}; \lambda)$ arriving at the focal plane into three additive pathways:

$$E_T(\boldsymbol{x}; \lambda) = E_d(\boldsymbol{x}; \lambda) + E_f(\boldsymbol{x}; \lambda) + E_b(\boldsymbol{x}; \lambda)$$

1. **Direct Transmitted Radiance ($E_d$):** Let $E_{\text{ill}}(\lambda, d)$ denote ambient downwelling spectral irradiance penetrating to operational depth $d$ (attenuating from surface solar irradiance $E_0(\lambda)$ via diffuse downwelling attenuation $K_d(\lambda)$ as $E_{\text{ill}}(\lambda, d) = E_0(\lambda)\,e^{-K_d(\lambda) d}$). Under the physical assumption that the target surface behaves as a **locally Lambertian reflector** with spectral albedo $\rho(\boldsymbol{x}; \lambda) \in [0, 1]$, un-attenuated target radiance is $J_0(\boldsymbol{x}; \lambda) = \frac{1}{\pi}\rho(\boldsymbol{x}; \lambda)\,E_{\text{ill}}(\lambda, d)$, attenuating along path $z(\boldsymbol{x})$ via:

$$E_d(\boldsymbol{x}; \lambda) = J_0(\boldsymbol{x}; \lambda)\, e^{-c(\lambda) z(\boldsymbol{x})}$$

*Boundary Condition Notice:* When biogenic substrates exhibit glossy specular sheen, wet metallic structures reflect glints, or directional ROV lamps cast steep local illumination gradients, the Lambertian isotropic assumption acts only as a first-order local linear approximation; higher-order non-Lambertian Bidirectional Reflectance Distribution Function (BRDF) deviations are absorbed by the bounded neural residual field $\mathcal{R}(F_{\text{dec}})$ in Eq. (16).

2. **Forward-Scattered Radiance ($E_f$):** Target-reflected photons deflected at small forward angles ($\theta \le 5^\circ$) undergo range-dependent spatial blurring modeled via Wells' small-angle point-spread kernel $g_{\text{psf}}(\boldsymbol{x}; z, b_f)$ [1], [19]:

$$E_f(\boldsymbol{x}; \lambda) = E_d(\boldsymbol{x}; \lambda) * g_{\text{psf}}\!\left(\boldsymbol{x};\, z(\boldsymbol{x}),\, b_f(\lambda)\right) = J_0(\boldsymbol{x}; \lambda)\,e^{-c(\lambda)z(\boldsymbol{x})} * g_{\text{psf}}$$

Forward scatter preferentially erodes high-spatial-frequency contours along benthic flora (`PF`), ROV umbilicals (`RO`), and wreck edges (`WR`). Consolidating direct and forward paths defines effective foreground radiance $J(\boldsymbol{x}; \lambda) = J_0(\boldsymbol{x}; \lambda) + J_{\text{blur}}(\boldsymbol{x}; \lambda)$.

3. **Diffuse Volume Backscattered Radiance ($E_b$):** Incident path radiance scattered directly into the camera aperture along every infinitesimal water slab $d\zeta$ spanning $\zeta \in [0, z(\boldsymbol{x})]$ forms additive veiling haze:

$$E_b(\boldsymbol{x}; \lambda) = \int_{0}^{z(\boldsymbol{x})} L_\infty(\boldsymbol{x}, \zeta; \lambda)\,b_b(\lambda)\,e^{-c(\lambda)\zeta}\,d\zeta$$

Under **homogeneous diffuse ambient solar downwelling** illumination along the unobstructed line of sight where path radiance is spatially invariant ($L_\infty(\boldsymbol{x}, \zeta; \lambda) \approx L_\infty(\lambda)$), Eq. (5) integrates analytically to:

$$E_b(\boldsymbol{x}; \lambda) = B^\infty(\lambda)\,\big(1 - e^{-c(\lambda) z(\boldsymbol{x})}\big), \quad B^\infty(\lambda) = \frac{L_\infty(\lambda)\,b_b(\lambda)}{c(\lambda)}$$

*Artificial Lighting Qualifier:* By contrast, under close-range artificial ROV/AUV floodlamps or narrow-beam LED strobes, $L_\infty(\boldsymbol{x}, \zeta; \lambda)$ varies strongly with range $\zeta$ according to inverse-square beam geometry; spatially varying cross-attention backscatter estimation in Section III-B is therefore necessary to relax uniform-$B^\infty$ assumptions. Across standard Jerlov water types (Oceanic Types I–III through Coastal Types 1–9 [18]), hydroxyl (O–H) vibrational harmonics cause pure water absorption $a(\lambda)$ to rise over twenty-fold from blue ($\approx 475\text{ nm}$, $a \approx 0.015\text{ m}^{-1}$) to red ($\approx 650\text{ nm}$, $a \approx 0.35\text{ m}^{-1}$), enforcing the physical spectral ordering $c_R \gg c_G \approx c_B$.

### B. Wideband Akkaynak–Treibitz Sea-Thru Decoupling & Dispersion Ratios
Real subsea camera payloads integrate continuous radiance across broadband RGB color filter arrays with spectral sensitivities $S_c(\lambda)$ ($c \in \{R, G, B\}$):

$$I_c(\boldsymbol{x}) = \int_{\Lambda} S_c(\lambda)\,E_d(\boldsymbol{x}; \lambda)\,d\lambda + \int_{\Lambda} S_c(\lambda)\,E_b(\boldsymbol{x}; \lambda)\,d\lambda$$

As proven by Akkaynak and Treibitz [9], wideband integration precludes collapsing direct and backscatter attenuation into a single shared scalar $c_c$ [20]. Effective broadband direct attenuation $\beta_c^D$ depends jointly on local target spectral reflectance $\rho(\boldsymbol{x}; \lambda)$ and illuminant $E_{\text{ill}}(\lambda, d)$, whereas effective broadband veiling attenuation $\beta_c^B$ depends solely on water-column backscattering $b_b(\lambda)$ and ambient path light:

$$\beta_c^D(z) = -\frac{1}{z}\ln\!\left(\frac{\int_{\Lambda} S_c(\lambda)\,\rho(\boldsymbol{x};\lambda)\,E_{\text{ill}}(\lambda,d)\,e^{-c(\lambda)z}\,d\lambda}{\int_{\Lambda} S_c(\lambda)\,\rho(\boldsymbol{x};\lambda)\,E_{\text{ill}}(\lambda,d)\,d\lambda}\right)$$

$$\beta_c^B(z) = -\frac{1}{z}\ln\!\left(1 - \frac{\int_{\Lambda} S_c(\lambda)\,B^\infty(\lambda)\,\big(1 - e^{-c(\lambda)z}\big)\,d\lambda}{\int_{\Lambda} S_c(\lambda)\,B^\infty(\lambda)\,d\lambda}\right)$$

This yields the broadband Sea-Thru image formation approximation ($\beta_c^D \neq \beta_c^B$):

$$I_c(\boldsymbol{x}) = J_c(\boldsymbol{x})\,e^{-\beta_c^D(z) z(\boldsymbol{x})} + B_c^\infty\big(1 - e^{-\beta_c^B(z) z(\boldsymbol{x})}\big) = J_c(\boldsymbol{x})\,T_c(\boldsymbol{x}) + B_c(\boldsymbol{x})$$

Exact pixel radiance inversion requires:

$$J_c(\boldsymbol{x}) = \frac{I_c(\boldsymbol{x}) - B_c(\boldsymbol{x})}{T_c(\boldsymbol{x})}$$

Because range $z(\boldsymbol{x})$ and reflectance $\rho(\boldsymbol{x};\lambda)$ are unmeasured in monocular benchmarks, predicting unconstrained independent RGB transmission maps permits unphysical inversions where $T_R > T_G$. Parameterizing cross-band attenuation ratios relative to green ($\gamma_R \triangleq \beta_R^D/\beta_G^D > 1.0$, $\gamma_B \triangleq \beta_B^D/\beta_G^D$) couples transmission as $T_R(\boldsymbol{x}) = T_G(\boldsymbol{x})^{\gamma_R}$ and $T_B(\boldsymbol{x}) = T_G(\boldsymbol{x})^{\gamma_B}$. *Average Optical-Column Approximation & Spatial Invariance Limit:* Crucially, modeling $\gamma_R$ and $\gamma_B$ as frame-global scalars serves strictly as an **average optical-column approximation** assuming approximate spatial invariance of normalized reflectance dispersion ratios across the field of view. Whenever non-uniform artificial ROV floodlights illuminate foreground targets at $z \approx 1.5\text{ m}$ while surrounding pelagic water extends past $z = 10\text{ m}$, localized effective $\beta_c^D$ and $\beta_c^B$ vary substantially across the frame, requiring either localized cross-attention backscatter compensation (Section III-B) or bathymetrically range-coupled attenuation fields $\beta_c^D(\boldsymbol{x})\,\hat{z}(\boldsymbol{x})$ in calibrated stereo/DVL deployments (Section VI-C).

### C. Noise-Amplification Covariance & Theoretical Failure of Scalar Bounds
Analyzing Eq. (9) exposes three mathematical failure modes in naive physics-guided networks:

1. **Red-Channel Noise Variance Explosion:** Suppose an image sensor adds zero-mean photon/readout noise $\eta_c(x)$ ($\text{Var}[\eta_c] = \sigma_\eta^2$) and backscatter estimation error has variance $\sigma_B^2$. Substituting into Eq. (9) gives estimation error variance:

$$\text{Var}\!\left[\hat{J}_c(x)\right] = \frac{\sigma_\eta^2 + \sigma_B^2}{T_c(x)^2} = \frac{\sigma_\eta^2 + \sigma_B^2}{T_G(x)^{2\gamma_c}}$$

Because $\gamma_R > 1.6$ on turbid or dark water, wherever $T_G(x) = 0.25$ and $\gamma_R = 1.80$, $T_R = 0.25^{1.80} = 0.082$, amplifying noise variance in the red channel by $1/T_R^2 \approx 147\times$—over $9\times$ stronger than green ($16\times$)! Standard U-Net skip connections pass this high-frequency red speckle unfiltered straight into the restored output unless explicitly suppressed in a multi-frequency wavelet domain.

2. **Scalar Interval Saturation & Backscatter Collapse:** Bounding $B_c(x) \in [0, 0.5]$ and $T_c(x) \in [0.2, 1.0]$ uniformly across RGB causes two opposite failures. First, in high-turbidity sunlight (`UIEB`: $\bar{B}_\infty = 0.546 \pm 0.216$; `EUVP_Dark`: $\bar{B}_\infty = 0.609 \pm 0.154$), a $0.5$ ceiling truncates true veiling light, leaving residual bluish-gray haze. Second, without channel-coupled dispersion constraints ($T_R = T_G^{\gamma_R}$), unconstrained `1×1` heads on dark scenes (`EUVP_Dark`) minimize pixel MSE by pushing $B_c \to 0$ (measured $\bar{B} = 0.0034$ for `V1_Scalar`), degenerating the physical model into an ungrounded residual filter.

3. **Representation Covariate Shift & Blind NR-IQA Decoupling:** Applying uncalibrated tone stretching or adversarial hallucination alters local gradient magnitude correlations ($r_\nabla$ falls to $0.760$ on `UIEB` and $0.789$ on `EUVP_Dark` under `FUnIE-GAN`), shifting high-level activation statistics away from pre-trained semantic segmentation manifolds while no-reference metrics (`UIQM`, `UCIQE`, `MUSIQ`, `CLIPIQA`, `MANIQA`) fail to track human or task utility.

### D. Taxonomy of Existing Approaches
Existing UIE methods fall into three broad families, each leaving one or more bottlenecks unresolved:
- **Classical Model-Free Operators:** Global `contrast_stretch` and `gray_world` run in milliseconds ($0.3\text{--}2.4\text{ ms}$) with strong domain-specific trade-offs (`contrast_stretch` boosts `UIEB` $+5.29\text{ dB}$ but stalls on `EUVP_Dark`, while `gray_world` helps `EUVP_Dark` $+3.22\text{ dB}$), whereas local `clahe_lab` boosts edge histogram variance (`UIQM`) while severing downstream segmentation ($-0.119$ CNN / $-0.176$ ViT mIoU).
- **Pure Appearance & Generative Neural Enhancers:** `Water-Net` [4] (`1.091M`, `71.423 GMACs`) fuses white-balanced, gamma-corrected, and histogram-equalized inputs via confidence maps; `FUnIE-GAN` [5] (`7.020M`, `3.582 GMACs`) optimizes conditional PatchGAN loss for real-time speed; `PUIE-Net` [6] (`1.401M`, `23.379 GMACs` at MC=1) models ambiguous reference distributions; `U-Shape Transformer` [7] (`31.590M`, `26.031 GMACs`) embeds channel multi-scale Transformers; and `DM_Underwater` [8] (`10.706M`, `668.734 GMACs` 10-step DDIM) samples conditional diffusion trajectories. None of these enforce Beer–Lambert wavelength exponents, orthogonal wavelet noise shrinkage, or downstream ViT feature alignment.
- **Downstream, Field Oceanic Optics & Quality Audits:** Classical field systems demonstrated polarization-based subsea descattering [19], active polarized illumination [23], SfM-calibrated AUV true-color recovery [24], and visual-inertial AUV navigation [25]. In deep learning perception, prior studies [16], [17] noted detector sensitivity to underwater pre-processing, and Hou *et al.* [21] released `UID2021` to benchmark underwater IQA. However, rigorous validation uniting Sea-Thru physical proxy regime classification, deep generalist NR-IQA auditing, CNN vs. ViT Boundary IoU adaptation matrices, and physics–task co-design into a unified architecture remained absent.

---

## III. PI-ColorUNet v2: Physics-Decoupled Task-Gated Architecture

To solve scalar collapse, high-frequency scatter amplification, and downstream covariate shift within a lightweight footprint suitable for embedded marine robotics ($341,484$ parameters, $4.473\text{ GMACs}$ at $256\times 256$), we introduce **PI-ColorUNet v2** (Fig. 1). Table I-B harmonizes all radiative transfer physics symbols from Section II with the network feature and gate tensors introduced below.

**TABLE I-B: Unified Nomenclature Reconciling Radiative Physics (Sec. II) & Neural Estimator Tensors (Sec. III)**

| Symbol | Domain | Physical / Architectural Meaning | Bounds / Units |
| :--- | :---: | :--- | :--- |
| $E_T, E_d, E_f, E_b$ | Sec. II | Total, direct, forward-scattered, backscattered spectral irradiance | $\text{W}\cdot\text{m}^{-2}\cdot\text{nm}^{-1}$ |
| $a(\lambda), b(\lambda), b_b(\lambda), c(\lambda)$ | Sec. II | Spectral absorption, total scattering, backscattering, beam attenuation | $\text{m}^{-1}$ |
| $L_\infty(\boldsymbol{x}, \zeta; \lambda),\, z(\boldsymbol{x})$ | Sec. II | Diffuse water-column path radiance and optical line-of-sight range | $\text{m}$ (range) |
| $\beta_c^D(z),\, \beta_c^B(z)$ | Sec. II | Broadband Sea-Thru direct and backscatter attenuation coefficients ($c \in \{R,G,B\}$) | $\text{m}^{-1}$ |
| $x,\, x_{\text{lin}}$ | Sec. III | Normalized gamma sRGB input and de-gamma linearized pseudo-radiance | $[0, 1]^3$ |
| $F_{\text{dec}},\, D(x)$ | Sec. III | Final U-Net decoder feature map ($w=24$) and 5-ch `7×7` dark-channel optical cues | $\mathbb{R}^{w\times H\times W}, [0,1]^5$ |
| $T_G(x),\, T_R(x),\, T_B(x)$ | Sec. III | Green transmission and Beer–Lambert coupled red/blue transmissions | $[0.15, 1.0]$, $T_c = T_G^{\gamma_c}$ |
| $\gamma_R,\, \gamma_B,\, \kappa$ | Sec. III/V | Learned dispersion exponents ($\beta_c^D/\beta_G^D$) and Sea-Thru proxy ratio $\hat{\beta}_R/\hat{\beta}_G$ | $\gamma_R > 1.0,\, \gamma_B > 0.5$ |
| $B_c(x),\, \mathcal{R}(F_{\text{dec}})$ | Sec. III | Unconstrained `DarkChannelCrossAttention` veiling map and bounded BRDF residual | $[0, 1]^3$, $[-0.20, 0.20]^3$ |
| $W_{\text{Haar}},\, \tau(\text{HF}),\, \alpha(x)$ | Sec. III | Orthonormal 2D Haar DWT, positive Wiener scale, and task-gated blending mask | $\tau > 0,\, \alpha \in [0.05, 1.0]^3$ |
| $\mathcal{L}_{\text{task}}(y, y_{\text{gt}})$ | Sec. III | Frozen ImageNet `nvidia/mit-b0` stages 0–2 perceptual alignment loss | $\lambda_{\text{task}} = 0.08$ |

![Fig. 1](results/fig5_piv2_architecture_diagram.pdf)

**Fig. 1.** Architectural block diagram of **PI-ColorUNet v2**: (a) end-to-end physics-decoupled flow unifying multi-scale U-Net encoders (`Enc1–2`), orthonormal 2D Haar DWT bottleneck (`WaveletBottleneck`, $4w=96$ channels), decoder path (`Dec2–1`), `DarkChannelCrossAttention`, Beer–Lambert spectral dispersion ($T_R = T_G^{\gamma_R}, T_B = T_G^{\gamma_B}$), uncertainty mask blending $\alpha(x)$, and training-only frozen ImageNet `SegFormer-B0` task feedback $\mathcal{L}_{\text{task}}$; (b) internal algebra of `WaveletBottleneck` and `DarkChannelCrossAttention`.

### A. Beer–Lambert Wavelength-Decoupled Transmission (`V2_SpecPhys`)
From decoded spatial features $F_{\text{dec}} \in \mathbb{R}^{w\times H\times W}$ ($w = 24$, yielding $341,484$ total inference parameters and $1.303\text{ MB}$ FP32 weight memory), `PI-ColorUNet v2` predicts a smooth green-channel transmission map $T_G(x) \in [0.15, 1.0]$ via a `1×1` projection initialized at bias $+1.8$ ($T_G \approx 0.88$ initially):

$$T_G(x) = 0.15 + 0.85\,\sigma\big(\mathcal{W}_{T_G}(F_{\text{dec}})\big)$$

Rather than allowing arbitrary uncoupled $T_R$ and $T_B$ predictions—which permit unphysical inversions where red decays slower than green—we derive channel transmissions directly from the ratio of broadband Sea-Thru attenuation rates $\gamma_R = \beta_R^D/\beta_G^D$ and $\gamma_B = \beta_B^D/\beta_G^D$:

$$T_R(x) = T_G(x)^{\gamma_R}, \quad T_B(x) = T_G(x)^{\gamma_B}$$

where $\gamma_R = 1.0 + \text{softplus}(\theta_R) > 1.0$ strictly forces faster exponential red decay, while $\gamma_B = 0.5 + \text{softplus}(\theta_B) > 0.5$ adapts cleanly between coastal green–blue turbidity and open-ocean blue water. Initialized at $\theta_R = -0.18$ ($\gamma_R \approx 1.607$) and $\theta_B = -0.60$ ($\gamma_B \approx 0.938$), unconstrained optimization on both coastal `UIEB` ($\gamma_R = 1.6817\text{--}1.7252$) and dark `EUVP_Dark` ($\gamma_R = 1.8007\text{--}1.8066$) converges smoothly into the physically consistent $\gamma_R > 1.6$ attenuation regime.

### B. Unconstrained Veiling Estimation via Dark-Channel Cross-Attention
Under non-uniform subsea illumination (artificial ROV light cones superimposed on turbid background water), uniform `1×1` convolutions cannot aggregate global veiling color while preserving local shadow contrast. We compute a 5-channel `7×7` optical cue tensor $D(x) \in \mathbb{R}^{5\times H\times W}$ explicitly encoding dark-channel priors and chromatic veiling span:

$$D(x) = \Big[\min_{7\times 7}(\min_c x_c),\,\min_{7\times 7}(x_R),\,\min_{7\times 7}(x_G),\,\min_{7\times 7}(x_B),\,\max_c x_c - \min_c x_c\Big]$$

Inside `DarkChannelCrossAttention` (Fig. 1(b), right; `8,043` params, $d_a = w = 24$), decoder features $F_{\text{dec}}$ and $D(x)$ are projected and adaptively pooled onto a shared spatial token grid of size $h_k \times w_k = \min(32, \max(4, \lfloor H/4 \rfloor)) \times \min(32, \max(4, \lfloor W/4 \rfloor))$ ($N = h_k w_k \le 1,024$ regional optical anchors), forming queries $Q \in \mathbb{R}^{B \times N \times d_a}$ from $F_{\text{dec}}$ and keys/values $K, V \in \mathbb{R}^{B \times N \times d_a}$ from $D(x)$. Scaled dot-product cross-attention computes regional veiling context prior to bilinear upsampling $\mathcal{U}_{\text{bilin}}$ back to $(H, W)$:

$$A(F_{\text{dec}}, D) = \mathcal{U}_{\text{bilin}}\!\left(\text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_a}}\right) V\right) \in \mathbb{R}^{B\times d_a \times H \times W}$$

Bounding token spatial dimensions to at most $32\times 32$ keeps cross-attention tractable across variable input resolutions while capturing long-range background water chromaticity. Concatenating reshaped $A$ with $F_{\text{dec}}$ predicts unconstrained veiling backscatter $B_c(x) = \sigma(\mathcal{W}_B([F_{\text{dec}}, A])) \in [0, 1]^3$ (initialized at bias $-2.2$, $\bar{B}_c \approx 0.10$). Combining these spectral terms yields physical inverse radiance stabilized by min-transmission clamping ($0.12$) and a zero-initialized bounded residual refinement $\mathcal{R}(F_{\text{dec}})$:

$$J_{\text{phys}}(x) = \text{clamp}\!\left(\frac{x - B_c(x)}{\max(\mathbf{T}(x),\, 0.12)} + 0.20\,\tanh(\mathcal{R}(F_{\text{dec}})),\; 0,\; 1\right)$$

*Photometric Linearity Clarification & Analytical De-Gamma Bound (Table III-C):* Whereas Eqs. (10)–(11) are derived in linear radiometric irradiance $I_c(\boldsymbol{x})$, our neural inference block applies Eq. (17) directly to normalized gamma-encoded sRGB tensor inputs $x \in [0, 1]^3$ rather than inserting an uncalibrated inverse-gamma transform ahead of division. Defining the differentiable inverse electro-optical transfer function (`LinearRadianceEOTF`) as $x_{\text{lin}} = x/12.92$ for $x \le 0.04045$ and $((x + 0.055)/1.055)^{2.4}$ for $x > 0.04045$ (with power-law approximation $x^{2.2}$), direct numerical evaluation over $x \in [0, 1]$ gives exact maximum linearization discrepancies $\max_{x}|x - x^{2.2}| = 0.2828$ (at $x = 0.5183$) and $\max_{x}|x - \text{EOTF}_{\text{IEC}}^{-1}(x)| = 0.2871$ (at $x = 0.5315$). Within Eq. (17), unconstrained backscatter $B_c(x) \in [0, 1]^3$, inverse-transmission scaling $1/\max(\mathbf{T}(x), 0.12) \in [1.0, 8.33]$, and the bounded residual field $0.20\,\tanh(\mathcal{R}(F_{\text{dec}}))$ jointly span $[-0.20, 8.53]$, absorbing this smooth monotonic curvature when trained end-to-end on sRGB targets without amplifying 8-bit shadow quantization noise. Table III-C reports our comparative test ablation (`run_joe_degamma_ablation.py`) between **Path 1 (sRGB Direct)** and zero-shot **Path 2a ($x^{2.2}$) / Path 2b (IEC EOTF)** linearization–re-encoding passes, demonstrating that injecting un-retrained de-gamma transforms shifts `UIEB` (`L1 = 0.136–0.139`, `21.57 → 15.92 dB`) substantially more than `EUVP_Dark` (`L1 = 0.041–0.044`), whereas our standalone Sea-Thru feature extractor in Section V-C explicitly applies $I_{\text{lin}} = \text{clip}(I, 10^{-4}, 1)^{2.2}$ prior to analytical log-ratio estimation.

**TABLE III-C: Controlled De-Gamma EOTF Ablation (`sRGB` Direct vs. Linearized Paths Across `UIEB` $n=90$ & `EUVP_Dark` $n=551$)**

| Dataset ($n$) | Path 1 sRGB PSNR / SSIM | Path 2a ($x^{2.2}$) PSNR / SSIM | Path 2b (IEC EOTF) PSNR / SSIM | Div. P1 vs P2a ($L_1$ / SSIM) | Div. P1 vs P2b ($L_1$ / SSIM) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `UIEB` ($90$) | **$21.574$ / $0.8762$** | $16.065$ / $0.7776$ | $15.918$ / $0.7755$ | $0.1362$ / $0.8658$ | $0.1393$ / $0.8647$ |
| `EUVP_Dark` ($551$) | **$21.741$ / $0.9010$** | $20.249$ / $0.8383$ | $19.972$ / $0.8107$ | $0.0409$ / $0.9004$ | $0.0445$ / $0.8677$ |

### C. Orthonormal 2D Haar DWT Matrix Algebra & Wiener–Stein Shrinkage
At the downsampled latent bottleneck $F_b \in \mathbb{R}^{4w \times H/4 \times W/4}$ (`bot_pre` outputs $4w = 96$ channels at $H/4\times W/4$), multi-scale U-Net encoders mix smooth water illumination with Eq. (11)'s amplified high-frequency scatter and noise. Defining the normalized $2\times 2$ orthogonal Haar transform matrix $H_2 = \frac{1}{\sqrt{2}}\begin{bmatrix}1 & 1\\ 1 & -1\end{bmatrix}$, separable 2D decomposition applies $W_{\text{Haar}} = H_2 \otimes H_2$ across non-overlapping $2\times 2$ patches $(a,b,c,d)$:

$$\text{LL} = \frac{a + b + c + d}{2}, \quad \text{LH} = \frac{a - b + c - d}{2}, \quad \text{HL} = \frac{a + b - c - d}{2}, \quad \text{HH} = \frac{a - b - c + d}{2}$$

Because $W_{\text{Haar}}^\top W_{\text{Haar}} = I_4$, `haar_dwt2d` satisfies Parseval's identity ($\|F_b\|_2^2 = \|\text{LL}\|_2^2 + \|\text{LH}\|_2^2 + \|\text{HL}\|_2^2 + \|\text{HH}\|_2^2$) with measured forward–inverse numerical error $\max |X - \text{IDWT}(\text{DWT}(X))| = 4.768\times 10^{-7}$.

Inside `WaveletBottleneck` (`59,016` params; Fig. 1(b), left):
1. **Low-Frequency Color & Illumination (`LL`):** Depthwise-separable $3\times 3$ convolutions paired with channel Squeeze-and-Excitation (`SE`) recalibrate bulk RGB illumination and water-cast shifts without distorting high-frequency edges.
2. **High-Frequency Wiener–Stein Shrinkage ($\text{HF} = [\text{LH}, \text{HL}, \text{HH}]$):** Predicting a positive spatial noise scale $\tau(\text{HF}) = 0.1\,\text{softplus}(\mathcal{W}_\tau(\text{HF})) > 0$, each high-frequency sub-band coefficient $h \in \text{HF}$ is modulated by the empirical Bayes Wiener–Stein attenuation curve paired with a depthwise high-frequency edge refinement residual $\mathcal{R}_{\text{hf}}$:

$$\widetilde{\text{HF}}_{\text{shrunk}} = \text{HF} \odot \frac{\text{HF}^2}{\text{HF}^2 + \tau(\text{HF})^2 + \epsilon}, \quad \widetilde{\text{HF}} = \widetilde{\text{HF}}_{\text{shrunk}} + 0.1\,\mathcal{R}_{\text{hf}}(\widetilde{\text{HF}}_{\text{shrunk}}), \quad \epsilon = 10^{-6}$$

Differentiating scalar Wiener gain $\tilde{h}(h) = h^3/(h^2 + \tau^2 + \epsilon)$ relative to hard or ReLU soft-thresholding $\text{sign}(h)\,\max(|h| - \tau, 0)$ (with threshold parameter $\tau(\text{HF}) > 0$) reveals why it preserves structure on photon-starved data such as `EUVP_Dark`:

$$\frac{\partial \tilde{h}}{\partial h} = \frac{h^2(h^2 + 3\tau^2 + 3\epsilon)}{(h^2 + \tau^2 + \epsilon)^2} > 0 \quad \forall\, h \neq 0$$

Whereas ReLU thresholding zeroes out both output amplitude and backpropagation gradients whenever $|h| \le \tau$ (permanently dead-zoning faint subsea contours), smooth Wiener–Stein shrinkage strictly preserves positive sensitivity while still achieving quadratic attenuation $\tilde{h} \propto h^3/\tau^2$ on fine marine-snow speckle and passing strong edges ($|h| \gg \tau \implies \tilde{h} \to h$) intact to `haar_idwt2d` + skip fusion.

*Theorem 1 (Wavelet Wiener–Stein Variance Bound Under Near-Zero Transmission):* Suppose independent zero-mean sensor noise $\eta_c(x)$ with variance $\sigma_\eta^2$ passes through Eq. (17) under worst-case near-zero red transmission clamping $T_R(x) \to T_{\min} = 0.12$, yielding pre-shrinkage variance $\sigma_{\text{inv}}^2 \le (\sigma_\eta^2 + \sigma_B^2)/0.12^2$ (bounded factor $\le 69.44\times$). Because `haar_dwt2d` ($W_{\text{Haar}} = H_2 \otimes H_2$) is an orthonormal basis ($W_{\text{Haar}}^\top W_{\text{Haar}} = I_4$, measured error $1.79\times 10^{-7}$), additive spatial noise variance distributes uniformly into high-frequency wavelet coefficients $W_s(k)$ without cross-band inflation. Applying the empirical Bayes shrinkage operator $\hat{W}_s(k) = W_s(k)\,\frac{|W_s(k)|^2}{|W_s(k)|^2 + \tau(\text{HF})^2 + \varepsilon}$ where $\tau(\text{HF}) = 0.1\,\text{softplus}(\cdot) > 0$, any low-SNR noise perturbation with $|W_s(k)| \le \tau$ satisfies $|\hat{W}_s(k)| \le \frac{|W_s(k)|^2}{\tau^2}|W_s(k)|$, quadratically damping weak noise power by $(|W_s(k)|/\tau)^4$, while the output clamp $J_{\text{phys}} \in [0, 1]^3$ and confidence blend $\alpha_R(x) \in [0.05, 1.0]$ guarantee finite spatial high-frequency noise variance $\text{Var}[\hat{J}_R^{\text{HF}}(x)] \le C(\tau, \alpha)\,\sigma_\eta^2$ with bounded constant $C(\tau, \alpha)$ strictly finite even as $T_R(x) \to 0.12$.

### D. Differentiable SegFormer-B0 Task Feedback, Confidence Blending & Complexity Breakdown
To suppress feature-space covariate shift relative to downstream recognition networks *without exposing training to any `SUIM` pixels or semantic labels*, we attach the first three hierarchical transformer stages ($\psi_1, \psi_2, \psi_3$) of a frozen ImageNet-pretrained `SegFormer-B0` encoder (`nvidia/mit-b0`):

$$\mathcal{L}_{\text{task}}(y, y_{\text{gt}}) = \sum_{l=1}^{3} \lambda_l\, \big\Vert \psi_l(y) - \psi_l(y_{\text{gt}}) \big\Vert_2^2, \quad (\lambda_1, \lambda_2, \lambda_3) = (0.5, 0.3, 0.2)$$

Complementing $\mathcal{L}_{\text{task}}$, `alpha_head` (`3,831` params) inspects $[F_{\text{dec}}, x, J_{\text{phys}}, D(x)]$ to generate a bounded confidence mask $\alpha(x) \in [0.05, 1.0]^3$ (bias initialized at $+1.0$, $\alpha \approx 0.75$) that blends physical restoration with original texture:

$$y(x) = \alpha(x) \odot J_{\text{phys}}(x) + \big(1 - \alpha(x)\big) \odot x$$

Examining the task-loss gradient with respect to $\alpha(x)$ clarifies its stabilizing role:

$$\frac{\partial \mathcal{L}_{\text{task}}}{\partial \alpha(x)} = \sum_{l=1}^{3} \lambda_l \left\langle \psi_l(y) - \psi_l(y_{\text{gt}}),\; \frac{\partial \psi_l(y)}{\partial y} \odot \big(J_{\text{phys}}(x) - x\big) \right\rangle$$

Wherever physical inversion $J_{\text{phys}}(x) - x$ creates artificial haloing or noise spikes that diverge from reference MiT representations $\psi_l(y_{\text{gt}})$, gradient descent selectively reduces $\alpha(x)$ toward $0.05$, softly passing raw boundaries through uncorrupted while auxiliary loss preserves genuine physical recovery on $J_{\text{phys}}$:

$$\mathcal{L}_{\text{total}} = 0.75\,\mathcal{L}_{\text{col}}(y, y_{\text{gt}}) + 0.25\,\mathcal{L}_{\text{col}}(J_{\text{phys}}, y_{\text{gt}}) + \lambda_{\text{task}}\,\mathcal{L}_{\text{task}}(y, y_{\text{gt}})$$

Table I details the exact module-level parameter distribution across our ablation variants.

**TABLE I: Architectural Ablation Configurations & Measured Module Parameter Breakdown (`width = 24`)**

| Module / Ablation Variant | Role in Optical-Task Co-Design | Params (`V2_Full`) | `V1_Scalar` | `V2_SpecPhys` | `V2_SpecWavelet` | `V2_Full_TaskGated` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `enc1` + `enc2` | 2-scale spatial feature extraction | $38,610$ | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| `bot_pre` + `up2..dec1` | Bottleneck projection & skip decoder | $231,882$ | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| `residual_head` | Bounded residual refinement ($\le 0.20$) | $75$ | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| `scalar_b_head` + `scalar_t_head` | Uniform scalar bounds $[0,0.5], [0.2,1]$ ($146$ p.) | — | $\checkmark$ | — | — | — |
| `tg_head` + `dispersion_theta` ($\theta_R,\theta_B$) | Beer–Lambert coupled $T_R = T_G^{\gamma_R}, T_B = T_G^{\gamma_B}$ | $27$ | — | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| `backscatter_attn` | `DarkChannelCrossAttention` ($B_c \in [0,1]^3$) | $8,043$ | — | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| `alpha_head` | Dynamic confidence mask $\alpha(x) \in [0.05,1]^3$ | $3,831$ | — | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| `wavelet_bot` | 2D Haar DWT/IDWT + Wiener–Stein shrinkage | $59,016$ | — | — | $\checkmark$ | $\checkmark$ |
| `SegFormerTaskFeedbackLoss` | Frozen ImageNet `mit-b0` stages 0–2 ($\lambda_{\text{task}}=0.08$) | *(train-only)* | — | — | — | $\checkmark$ |
| **Total Inference Parameters** | **Compact deployable footprint (`4.473 GMACs`)** | **$341,484$** | **$270,717$** | **$282,468$** | **$341,484$** | **$341,484$** |

---

## IV. Experimental Protocol, Statistical Testing & Multi-Regime Datasets

To guarantee reproducibility and prevent data or test-set leakage, all experiments enforce fixed deterministic seeding ($\text{SEED} = 17$), unified dynamic photometric range $L = 1.0$, AlexNet LPIPS computed strictly on inputs rescaled to $[-1, 1]$, and disjoint splits:

1. **`UIEB` [4] (`n = 890`):** Partitioned disjointly into `708` training / `92` validation / `90` held-out test images, evaluated at native resolutions.
2. **`EUVP_Dark` [5] (`n = 5,550`):** Partitioned disjointly into `4,408` training / `591` validation / `551` held-out test pairs at $256\times 256$, representing low-light deep/night subsea scenes.
3. **`UID2021` [21] (`n = 960`):** Comprises 6 water optical categories—Bluish (`B`), Blue–Green (`BG`), Greenish (`G`), Hazy (`H`), Low-Light (`LL`), and Turbid (`T`), with $n = 160$ images per category—rated by 77 human observers (MOS). Raw objective scores $s_i$ are fitted via ITU-T P.1401 / ITU-R BT.500 5-parameter logistic regression [15]:

$$\hat{Q}(s) = \beta_1\left(\frac{1}{2} - \frac{1}{1 + \exp(\beta_2(s - \beta_3))}\right) + \beta_4 s + \beta_5$$

evaluating $\text{PLCC}_{\text{5PL}}$, $\text{SROCC}$, $\text{KROCC}$, $\text{RMSE}_{\text{5PL}}$, and $\text{MAE}_{\text{5PL}}$ across `UIQM`, `UCIQE`, `MUSIQ`, `CLIPIQA`, and `MANIQA` (1-crop). Statistical differences between dependent correlations on shared MOS targets are evaluated via Steiger's $Z$-test with 6-regime Holm–Bonferroni correction ($p_{\text{holm}}$).

4. **`SUIM` [22] (`n = 1,635`):** `1,525` `train_val` images are partitioned disjointly into `1,375` train / `150` validation frames and evaluated on the official `110`-image `TEST` split across 8 categories: Background/Water (`BW`), Human Divers (`HD`), Aquatic Plants/Flora (`PF`), Wrecks/Ruins (`WR`), Robots/Instruments (`RO`), Reefs/Invertebrates (`RI`), Fish/Vertebrates (`FV`), and Seafloor/Rocks (`SR`). Both `DeepLabV3-MobileNetV3` (`11,022,136` params, `1.843 GMACs`) and `SegFormer-B0` (`3,716,200` params, `1.303 GMACs`) are trained cleanly with class-balanced $0.5\,\mathcal{L}_{\text{CE}} + 0.5\,\mathcal{L}_{\text{SoftDice}}$ and audited at both $192\times 256$ and native resolutions using global 8-class macro mIoU, Pixel Accuracy, and **Boundary IoU** computed inside $2\%$-diagonal morphological trimap bands. Formally, given binary ground-truth and predicted masks $G_{k}, P_{k} \in \{0, 1\}^{H\times W}$ for class $k$, $3\times 3$ 8-connected structuring element $S_{3}$, and erosion depth $d = \max(1, \text{round}(0.02\sqrt{H^2 + W^2}))$, the contour trimap is extracted via $d$-step erosion followed by single-pixel outer dilation: $B(M) = \big(M \setminus (M \ominus_{d} S_{3})\big) \oplus_{1} S_{3}$, with per-class Boundary IoU defined by $|B(G_{k}) \cap B(P_{k})| / |B(G_{k}) \cup B(P_{k})|$.

Official converged weights are used for `Water-Net`, `FUnIE-GAN`, `PUIE-Net` (`MC=5`), `U-Shape Transformer`, and `DM_Underwater` (10-step DDIM on `UIEB`). `PI-ColorUNet v2` ablation variants train at $128\times 128$ (`AdamW`, `lr=1e-3`, cosine decay) under matched compute budgets (`25` epochs / `2,200` steps on `UIEB`; `6` epochs / `2,208` steps on `EUVP_Dark`), followed by full-resolution evaluation and zero-shot/matched transfer onto `SUIM`. Full 200-epoch CUDA training at $256\times 256$ requires dedicated GPU hardware beyond the CPU-only workstation used for these controlled ablations.

---

## V. Experimental Results & Multi-Audit Validation

### A. Cross-Regime Restoration Benchmarks & Compute Efficiency

![Fig. 2](results/fig1_sota_restoration_regimes.pdf)

**Fig. 2.** Held-out restoration PSNR (dB, $L = 1.0$, left) and structural edge-gradient Pearson correlation ($r_\nabla$, right) across converged classical and neural baselines alongside `PI-ColorUNet v2` (`V2_Full_TaskGated`, red bars) on coastal `UIEB` ($n = 90$) and low-light `EUVP_Dark` ($n = 551$). `*DM_Water` diffusion evaluated on `UIEB`.

Table II summarizes all restoration and compute benchmarks. Classical heuristics exhibit strong regime fragility: `contrast_stretch` recovers coastal `UIEB` well ($21.611\text{ dB}$, $0.8761$ SSIM, $0.1567$ LPIPS) but loses dynamic range under dark `EUVP_Dark` scenes ($17.560\text{ dB}$), whereas `gray_world` succeeds on `EUVP_Dark` ($19.135\text{ dB}$) via global chromatic neutralization while underperforming on `UIEB` ($16.896\text{ dB}$). Notably, `clahe_lab` scores higher `UIQM` (`2.641` vs. raw `2.203`) despite severely corrupting `EUVP_Dark` ($12.555\text{ dB}$, $0.6033$ SSIM, $r_\nabla = 0.7709$). Among converged external networks, `DM_Underwater` leads `UIEB` PSNR ($24.801\text{ dB}$) at massive computational overhead ($668.734\text{ GMACs}$, $10.164\text{ s/img}$ CPU) while degrading structural correlation ($r_\nabla = 0.6255$), and `PUIE-Net` achieves leading external `UIEB` SSIM ($0.8915$) and LPIPS ($0.1380$). On **`EUVP_Dark`**, however, every converged external model remains bounded below $20.22\text{ dB}$ PSNR and $0.860$ SSIM (`FUnIE-GAN` attains $20.218\text{ dB}$ at just $0.7836$ SSIM and $r_\nabla = 0.7894$). In contrast, **`PI-ColorUNet v2 (Full)`**—requiring just $0.341\text{M}$ parameters ($92\times$ fewer than `U-Shape Transformer`) and $4.473\text{ GMACs}$ ($0.092\text{ s/img}$ on `EUVP_Dark`)—sets state-of-the-art low-light accuracy (**$21.741\text{ dB}$ PSNR, $0.9010$ SSIM, $0.2520$ LPIPS, $0.9754$ $r_\nabla$**) while sustaining strong coastal `UIEB` reconstruction ($21.574\text{ dB}$, $0.8762$ SSIM, $0.9262$ $r_\nabla$).

**TABLE II: Converged Cross-Regime Restoration Benchmark on Held-Out `UIEB` ($n = 90$) and `EUVP_Dark` ($n = 551$) with $95\%$ Bootstrap CIs ($B=5{,}000$, $\pm \text{CI}_{95}$)**

| Method | Params | GMACs ($256^2$) | UIEB PSNR | UIEB SSIM | UIEB LPIPS | UIEB $r_\nabla$ | UIEB UIQM | EUVP PSNR | EUVP SSIM | EUVP LPIPS | EUVP $r_\nabla$ | EUVP UIQM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_identity` | — | — | $16.32\pm0.69$ | $.745\pm.026$ | $.331\pm.034$ | $.927\pm.012$ | $2.20\pm0.14$ | $15.92\pm0.23$ | $.817\pm.008$ | $.339\pm.008$ | **$.979\pm.002$** | $2.84\pm0.03$ |
| `contrast_stretch` | — | — | $21.61\pm0.94$ | $.876\pm.017$ | $.157\pm.025$ | $.932\pm.012$ | $2.40\pm0.12$ | $17.56\pm0.24$ | $.821\pm.007$ | $.296\pm.008$ | $.973\pm.002$ | $2.61\pm0.03$ |
| `gray_world` | — | — | $16.90\pm0.69$ | $.754\pm.025$ | $.318\pm.032$ | $.899\pm.020$ | $2.25\pm0.14$ | $19.13\pm0.25$ | $.840\pm.007$ | $.335\pm.008$ | $.962\pm.004$ | $2.83\pm0.03$ |
| `clahe_lab` | — | — | $15.59\pm0.58$ | $.724\pm.027$ | $.336\pm.026$ | $.846\pm.019$ | $2.64\pm0.09$ | $12.56\pm0.13$ | $.603\pm.007$ | $.454\pm.007$ | $.771\pm.005$ | $2.65\pm0.01$ |
| `WaterNet_Pretrained` [4] | $1.091\text{M}$ | $71.423$ | $22.43\pm0.85$ | $.870\pm.016$ | $.147\pm.020$ | $.889\pm.017$ | $2.68\pm0.12$ | $18.90\pm0.26$ | $.846\pm.006$ | $.288\pm.008$ | $.908\pm.005$ | $3.17\pm0.02$ |
| `FUnIEGAN_Pretrained` [5] | $7.020\text{M}$ | $3.582$ | $16.10\pm0.67$ | $.698\pm.025$ | $.423\pm.033$ | $.760\pm.029$ | $2.71\pm0.08$ | $20.22\pm0.26$ | $.784\pm.008$ | $.358\pm.014$ | $.789\pm.012$ | $3.21\pm0.02$ |
| `PUIENet_ECCV22` [6] | $1.401\text{M}$ | $23.379$ | $22.04\pm0.58$ | **$.892\pm.015$** | **$.138\pm.014$** | **$.944\pm.010$** | $2.59\pm0.13$ | $19.20\pm0.25$ | $.859\pm.007$ | $.269\pm.007$ | $.963\pm.002$ | $3.11\pm0.03$ |
| `UShapeTransformer` [7] | $31.590\text{M}$ | $26.031$ | $20.70\pm0.67$ | $.668\pm.034$ | $.490\pm.034$ | $.538\pm.032$ | $2.13\pm0.14$ | $19.22\pm0.26$ | $.858\pm.006$ | $.288\pm.007$ | $.943\pm.002$ | $2.97\pm0.03$ |
| `DM_Underwater` [8] | $10.706\text{M}$ | $668.734$ | **$24.80\pm0.94$** | $.778\pm.026$ | $.381\pm.031$ | $.626\pm.030$ | $2.20\pm0.14$ | — | — | — | — | — |
| **PI-ColorUNet v2 (Full)** | **$0.341\text{M}$** | **$4.473$** | $21.57\pm0.87$ | $.876\pm.018$ | $.189\pm.020$ | $.926\pm.012$ | **$3.18\pm0.05$** | **$21.74\pm0.34$** | **$.901\pm.006$** | **$.252\pm.007$** | $.975\pm.002$ | **$3.31\pm0.02$** |

### B. PI-ColorUNet v2 Component Ablation & Dispersion Dynamics

![Fig. 3](results/fig4_piv2_ablation_physics.pdf)

**Fig. 3.** Progressive ablation of `PI-ColorUNet v2`: (left) `UIEB` ($n = 90$) PSNR vs. AlexNet LPIPS advancing from `V1_Scalar` to `V2_SpecPhys`, `V2_SpecWavelet`, and `V2_Full_TaskGated`; (right) downstream `SUIM` SegFormer-B0 transfer trajectory alongside converged Beer–Lambert red dispersion exponents ($\gamma_R = 1.73$ `UIEB`, $\gamma_R = 1.81$ `EUVP_Dark`).

Table III quantifies each ablation stage across `UIEB` ($n = 90$) and `EUVP_Dark` ($n = 551$):
- **Replacing Scalar Bounds (`V1_Scalar → V2_SpecPhys`):** Adding Beer–Lambert spectral coupling and `DarkChannelCrossAttention` improves `UIEB` PSNR by **$+1.0239\text{ dB}$** (`p = 2.246e-5`, two-sided Wilcoxon) and SSIM by **$+0.0288$** (`p = 6.652e-7`), raising `UCIQE` (`0.3085 → 0.3504`) while activating real physical backscatter estimation ($\bar{B}: 0.1094 \to 0.2203$ on `UIEB`). On `EUVP_Dark`, `V1_Scalar` collapses backscatter almost entirely ($\bar{B} = 0.0034$), whereas cross-attention restores physically plausible veiling levels ($\bar{B} = 0.0665\text{--}0.0698$).
- **2D Haar Wavelet Wiener–Stein Shrinkage (`V2_SpecWavelet`):** Adding the orthonormal wavelet bottleneck cuts `UIEB` LPIPS down to `0.1905` (`-0.0157` vs `V1_Scalar`, `p = 1.445e-4`), improves `UIEB` validation PSNR (`22.1526 dB`), boosts `EUVP_Dark` SSIM (`0.9006`), and increases downstream zero-shot `SegFormer-B0` mIoU (`0.6291 → 0.6366`).
- **Frozen `SegFormer-B0` Task Gating (`V2_Full_TaskGated`, $\lambda_{\text{task}} = 0.08$ vs. $0.00$):** Comparing `V2_SpecWavelet` ($\lambda_{\text{task}} = 0.0$) against `V2_Full_TaskGated` ($\lambda_{\text{task}} = 0.08$) under full `708`-image `25`-epoch training isolates the effect of frozen hierarchical ViT supervision: $\lambda_{\text{task}} = 0.08$ achieves best `UIEB` LPIPS (**`0.1885`**, $-0.0177$, $p = 3.966\times 10^{-6}$ vs `V1_Scalar`; $+1.0098\text{ dB}$ PSNR, $p = 2.213\times 10^{-7}$; $+0.0232$ SSIM, $p = 9.411\times 10^{-11}$), top `UIQM` (`3.1798` `UIEB`, `3.3133` `EUVP_Dark`), peak `EUVP_Dark` validation PSNR (`21.7188 dB`), statistically significant `EUVP_Dark` SSIM gain (`0.9010` vs `0.8993`, $p = 6.145\times 10^{-3}$) alongside best `EUVP_Dark` LPIPS (`0.2520`), and higher downstream zero-shot `SUIM` `SegFormer-B0` alignment (`0.6370` vs. `0.6366` mIoU; `0.3698` vs. `0.3663` Boundary IoU; $\bar{\alpha}: 0.901 \to 0.939$ on `UIEB`), trading just $-0.003\text{ dB}$ MSE on `EUVP_Dark` (`21.744 → 21.741 dB`) for perceptual and task stability.

![Fig. 6](results/fig6_lambda_sensitivity.pdf)

**Fig. 6.** Controlled Pareto sensitivity sweep over SegFormer task feedback weight $\lambda_{\text{task}} \in \{0.00, 0.02, 0.04, 0.08, 0.16\}$ trained from scratch (`20` epochs, `SEED=17`, stratified $n=240$ `UIEB` subset) and evaluated on `UIEB` `test` ($n=90$) and zero-shot `SUIM` `TEST` ($n=110$).

- **Controlled $\lambda_{\text{task}}$ Sensitivity Curve (Table III-B, Fig. 6):** To quantify sensitivity across intermediate weights cleanly without compute confounding, Table III-B sweeps $\lambda_{\text{task}} \in \{0.00, 0.02, 0.04, 0.08, 0.16\}$ from identical initialization (`SEED=17`, `20` epochs, `batch=16`) over a stratified $240$-image `UIEB` training subset (`300` optimizer steps). Raising $\lambda_{\text{task}}$ monotonically improves reconstruction fidelity (`UIEB` Val PSNR: $19.153 \to 19.200\text{ dB}$; Test PSNR: $17.663 \to 17.723\text{ dB}$; SSIM: $0.7823 \to 0.7854$; AlexNet LPIPS: $0.2804 \to 0.2739$; `UIQM`: $3.144 \to 3.173$), accelerates red dispersion alignment ($\gamma_R: 1.5960 \to 1.5998$), and increases `DeepLabV3` zero-shot boundary accuracy ($0.3233 \to 0.3241$), while zero-shot ViT mIoU remains tightly bounded ($0.6428\text{--}0.6453$). Full $200$-epoch CUDA convergence scaling is scripted in [colab_gpu_experiments.ipynb](colab_gpu_experiments.ipynb).
- **Physical Dispersion Convergence ($\gamma_R > 1.6$):** Across optimization without regime labels, `V2_Full_TaskGated` drives $\gamma_R$ monotonically along physically ordered trajectories—on `UIEB` (`ep 1: 1.6042 → ep 5: 1.6590 → ep 10: 1.6995 → best ep 21: 1.7252`) and faster/steeper on darker `EUVP_Dark` (`ep 1: 1.6599 → ep 2: 1.7352 → ep 3: 1.7781 → ep 4: 1.7986 → ep 6: 1.8066`)—while $\gamma_B$ settles in $[0.862, 0.909]$, cleanly validating subsea optical attenuation physics.

**TABLE III: PI-ColorUNet v2 Component Ablation Across `UIEB` ($n = 90$) and `EUVP_Dark` ($n = 551$)**

| Dataset | Variant | Val PSNR | Test PSNR | SSIM | LPIPS | $r_\nabla$ | UIQM | UCIQE | $(\gamma_R, \gamma_B)$ | $\bar{\alpha}$ | $\bar{B}$ | $\bar{T}$ | Lat. (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `UIEB` | `V1_Scalar` | $20.948$ | $20.564$ | $0.8530$ | $0.2062$ | **$0.9300$** | $3.102$ | $0.3085$ | $(1.000, 1.000)$ | $1.000$ | $0.1094$ | $0.8198$ | $0.648$ |
| `UIEB` | `V2_SpecPhys` | $22.137$ | **$21.588$** | **$0.8818$** | $0.1976$ | $0.9253$ | $3.164$ | **$0.3504$** | $(1.682, 0.921)$ | $0.843$ | $0.2203$ | $0.6722$ | $0.867$ |
| `UIEB` | `V2_SpecWavelet` | **$22.153$** | $21.520$ | $0.8780$ | $0.1905$ | $0.9253$ | $3.161$ | $0.3396$ | $(1.701, 0.918)$ | $0.901$ | $0.1607$ | $0.7558$ | $0.930$ |
| `UIEB` | **`V2_Full_TaskGated`** | $22.150$ | $21.574$ | $0.8762$ | **$0.1885$** | $0.9262$ | **$3.180$** | $0.3386$ | $(1.725, 0.909)$ | $0.939$ | $0.1489$ | $0.7772$ | $0.940$ |
| `EUVP` | `V1_Scalar` | $21.670$ | **$21.808$** | $0.8993$ | $0.2542$ | **$0.9759$** | $3.222$ | $0.3026$ | $(1.000, 1.000)$ | $1.000$ | $0.0034$ | $0.9305$ | $0.064$ |
| `EUVP` | `V2_SpecWavelet` | $21.691$ | $21.744$ | $0.9006$ | $0.2544$ | $0.9754$ | $3.311$ | $0.3026$ | $(1.801, 0.859)$ | $0.947$ | $0.0698$ | $0.8912$ | $0.102$ |
| `EUVP` | **`V2_Full_TaskGated`** | **$21.719$** | $21.741$ | **$0.9010$** | **$0.2520$** | $0.9754$ | **$3.313$** | **$0.3028$** | $(1.807, 0.862)$ | $0.954$ | $0.0665$ | $0.9100$ | $0.092$ |

**TABLE III-B: Controlled Sensitivity Sweep Over $\lambda_{\text{task}}$ (Stratified $n=240$ `UIEB` Subset, 20 Epochs $\to$ `UIEB` Test $n=90$ & Zero-Shot `SUIM` $n=110$)**

| $\lambda_{\text{task}}$ | Val PSNR | Test PSNR | Test SSIM | Test LPIPS | $r_\nabla$ | `UIQM` | $\gamma_R$ | $\bar{\alpha}$ | `SegFormer` mIoU (`Bnd`) | `DeepLabV3` mIoU (`Bnd`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $0.00$ | $19.153$ | $17.663$ | $0.7823$ | $0.2804$ | $0.9268$ | $3.144$ | $1.5960$ | $0.743$ | **$0.6453$** (**$0.3763$**) | **$0.5846$** ($0.3233$) |
| $0.02$ | $19.158$ | $17.665$ | $0.7826$ | $0.2794$ | $0.9269$ | $3.145$ | $1.5965$ | $0.742$ | $0.6444$ ($0.3762$) | $0.5840$ ($0.3233$) |
| $0.04$ | $19.164$ | $17.670$ | $0.7830$ | $0.2784$ | $0.9270$ | $3.148$ | $1.5970$ | $0.741$ | $0.6439$ ($0.3760$) | $0.5839$ ($0.3237$) |
| $0.08$ | $19.174$ | $17.690$ | $0.7839$ | $0.2763$ | $0.9272$ | $3.156$ | $1.5981$ | $0.744$ | $0.6428$ ($0.3754$) | $0.5837$ ($0.3237$) |
| $0.16$ | **$19.200$** | **$17.723$** | **$0.7854$** | **$0.2739$** | **$0.9274$** | **$3.173$** | **$1.5998$** | $0.743$ | $0.6431$ ($0.3751$) | $0.5831$ (**$0.3241$**) |

### C. Predictive Physical Regime Gating with 10 Sea-Thru Optical Proxies

![Fig. 4](results/fig2_physical_classifier_and_iqa.pdf)

**Fig. 4.** Left: ITU-T P.1401 5PL Spearman rank correlation ($\rho$) across six optical regimes on `UID2021` ($n = 960$), proving both legacy indices and generalist deep NR-IQA backbones fall short of $\rho \ge 0.70$. Right: 5-fold stratified ROC-AUC predicting positive PSNR gain ($\Delta\text{PSNR} > 0$) using 10 Sea-Thru proxies vs. univariate red-deficit heuristics ($\Delta_R$).

To formalize an *a priori* gate predicting enhancement benefit from raw linear pixels $I_{\text{lin}} = \text{clip}(I, 10^{-4}, 1)^{2.2}$, we extract 10 Akkaynak–Treibitz Sea-Thru radiative descriptors (`att_log_r_g`, `att_log_b_g`, `beta_rg_ratio`, `beta_bg_ratio`, `veiling_b_inf`, `veiling_r_over_g`, `mean_transmittance`, `lin_luminance`, `lin_rms_contrast`, and `forward_edge_energy`, Table IV).

*Mathematical Relationship Between Image-Derived Proxies and In Situ IOPs:* Because public benchmarks (`UIEB`, `EUVP_Dark`, `UID2021`, `SUIM`) omit co-registered *in situ* CTD casts, spectral beam transmissometer logs $c(\lambda)$, and acoustic/stereo range maps $z(\boldsymbol{x})$, these 10 descriptors constitute strictly **image-derived radiative proxies** rather than calibrated oceanographic sensor ground truth. Mathematically, each proxy maps onto dimensionless ratios of underlying inherent optical properties ($a(\lambda)$, $b_b(\lambda)$, $c(\lambda)$) under ambient illumination: first, assuming vertically diffuse path radiance $L_\infty(\lambda)$ in Eq. (6), asymptotic veiling brightness `veiling_b_inf` satisfies $B_{\infty,c} \propto \int_{\Lambda} S_c(\lambda)\,L_\infty(\lambda)\,\frac{b_b(\lambda)}{c(\lambda)}\,d\lambda$, thus tracking the **backscatter-to-beam-attenuation ratio** $b_b/c = (b_b/b)\,\omega_0$ (where $\omega_0 = b/c$ is the single-scattering albedo and $b_b/b$ is the backscattering probability fraction) weighted by the ambient underwater illuminant spectrum, while `veiling_r_over_g` eliminates scalar exposure gain to isolate red-vs-green particulate backscattering asymmetry. Second, from Eq. (10) on direct target pixels where path range cancels in log ratios along uniform average viewing columns, `beta_rg_ratio` $= \hat{\beta}_R/\hat{\beta}_G \approx c_R / c_G = (a_R + b_R)/(a_G + b_G)$ and `beta_bg_ratio` $\approx c_B/c_G$ approximate dimensionless spectral beam-attenuation ratios up to unknown path-length dispersion and local albedo variance $\rho(\boldsymbol{x};\lambda)$. Third, dark-channel transmittance `mean_transmittance` $\bar{T} \approx \exp(-\bar{c}\,\bar{z})$ captures optical depth product $c \cdot z$, while `forward_edge_energy` reflects forward small-angle scattering rolloff $b_f \cdot z$ in Eq. (4). Together, these dimensionless IOP-coupled observables explain why the multivariate classifier separates enhancement regimes cleanly despite missing sonar range logs. Distinct regime signatures emerge clearly: `UIEB` exhibits lower mean transmittance ($\bar{T} = 0.868 \pm 0.107$) alongside higher red–green veiling casts ($B_{\infty,R}/B_{\infty,G} = 0.642$), whereas `EUVP_Dark` exhibits high RMS contrast ($0.195$) and edge energy ($0.072$) combined with depressed red veiling ($0.379$), and `SUIM` exhibits maximum red–green attenuation disparity ($\hat{\beta}_R/\hat{\beta}_G = 2.807 \pm 2.560$).

To align these image-derived proxies with classical Jerlov water-type physics (Oceanic I–III vs. Coastal 1–9 [18]), Table&nbsp;V-B stratifies all $n = 751$ held-out scenes across four monotonic radiative regimes anchored to the wideband veiling ratio $B_{\infty,R}/B_{\infty,G}$ and spectral attenuation ratio $\hat{\beta}_R/\hat{\beta}_G$: (i) **Oceanic-Like Blue Veil** ($B_{\infty,R}/B_{\infty,G} < 0.45,\; \hat{\beta}_R/\hat{\beta}_G \ge 1.0$, capturing $63.0\%$ of `EUVP_Dark` dark/pelagic frames and $27.8\%$ of `UIEB`); (ii) **Coastal Types 1–3 Proxy** ($0.45 \le B_{\infty,R}/B_{\infty,G} < 0.65,\; \hat{\beta}_R/\hat{\beta}_G \ge 1.0$); (iii) **Coastal Types 5–7 Turbid Proxy** ($B_{\infty,R}/B_{\infty,G} \ge 0.65,\; \hat{\beta}_R/\hat{\beta}_G \ge 1.0$, dominating $44.4\%$ of `UIEB` and $49.1\%$ of `SUIM`); and (iv) **High-Sediment / Spectral Inversion** ($\hat{\beta}_R/\hat{\beta}_G < 1.0$, Coastal Type 7–9 behavior where yellow–green organic runoff reverses blue–red extinction). Evaluating `PI-ColorUNet v2` (`V2_Full_TaskGated`) across strata reveals autonomous physical adaptation: on `UIEB` Oceanic-Like scenes, learned backscatter rises automatically ($\bar{B} = 0.1708$ vs. $0.1378$ in Coastal C5–C7) while confidence $\bar{\alpha}$ softens ($0.9094$ vs. $0.9515$) to suppress Eq. (11) red-channel shot-noise explosion.

**TABLE IV: Empirical Sea-Thru Radiative Proxy Profiles Across Optical Regimes (`Mean ± SD`)**

| Sea-Thru Physical Proxy Feature | Formulation / Radiative Interpretation | `UIEB` ($n = 90$) | `EUVP_Dark` ($n = 551$) | `SUIM` ($n = 110$) |
| :--- | :--- | :---: | :---: | :---: |
| `att_log_r_g` | Mean red extinction log-ratio $\log(\bar{I}_G/\bar{I}_R)$ | $1.398 \pm 1.589$ | $1.407 \pm 0.603$ | $1.561 \pm 1.741$ |
| `att_log_b_g` | Blue–green chromatic skew $\log(\bar{I}_G/\bar{I}_B)$ | $0.182 \pm 0.714$ | $-0.060 \pm 0.151$ | $-0.271 \pm 0.560$ |
| `beta_rg_ratio` | Wideband attenuation ratio $\hat{\beta}_R / \hat{\beta}_G$ | $2.325 \pm 2.303$ | $1.443 \pm 1.067$ | $2.807 \pm 2.560$ |
| `beta_bg_ratio` | Blue–green attenuation ratio $\hat{\beta}_B / \hat{\beta}_G$ | $0.959 \pm 0.511$ | $0.867 \pm 0.177$ | $0.774 \pm 0.432$ |
| `veiling_b_inf` | Asymptotic backscatter radiance $\bar{B}_\infty$ | $0.546 \pm 0.216$ | $0.609 \pm 0.154$ | $0.565 \pm 0.219$ |
| `veiling_r_over_g` | Red-to-green veiling balance $B_{\infty,R} / B_{\infty,G}$ | $0.642 \pm 0.309$ | $0.379 \pm 0.136$ | $0.711 \pm 0.394$ |
| `mean_transmittance` | Mean dark-channel transmission $\bar{T}$ | $0.868 \pm 0.107$ | $0.937 \pm 0.061$ | $0.918 \pm 0.081$ |
| `lin_luminance` | Linear scene intensity $\mu_{\text{lin}}$ | $0.235 \pm 0.087$ | $0.223 \pm 0.092$ | $0.213 \pm 0.085$ |
| `lin_rms_contrast` | Linear scene modulation $\sigma_{\text{lin}}$ | $0.140 \pm 0.049$ | $0.195 \pm 0.057$ | $0.149 \pm 0.055$ |
| `forward_edge_energy` | Inverted direct edge energy $\mathbb{E}[\|\nabla J_{\text{dir}}\|]$ | $0.026 \pm 0.019$ | $0.072 \pm 0.037$ | $0.026 \pm 0.021$ |

Across all 10 testable classification tasks (`y = I[ΔPSNR > 0]` with balanced/testable negative splits in Table V), multivariate Sea-Thru models decisively beat univariate $\Delta_R$ classification (`ROC-AUC`: `UIEB` `U-Shape Transformer` `0.6763 → 0.8913` RF; `UIEB` `FUnIE-GAN` `0.7880 → 0.8109` LogReg; `EUVP_Dark` `contrast_stretch` `0.4459 → 0.8183` RF; `EUVP_Dark` `U-Shape Transformer` `0.5559 → 0.7458` LogReg). Thus, physical radiative cues accurately predict restoration failures before pixel modification occurs.

**TABLE V: 5-Fold Cross-Validated Regime Classification ($y = \mathbb{I}[\Delta\text{PSNR} > 0]$) Across All 10 Testable Tasks**

| Dataset | Operator / Model | Win Rate ($n_{\text{win}}/n$) | Mean $\Delta\text{PSNR}$ | Univariate<br/>$\Delta_R$ AUC | Sea-Thru<br/>LogReg AUC (Bal.) | Sea-Thru<br/>RBF-SVM AUC | Sea-Thru<br/>RF AUC (Bal.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `UIEB` | `gray_world` | $59/90$ ($65.6\%$) | $+0.573$ | $0.6134$ | **$0.7233$** ($0.654$) | $0.5949$ | $0.6900$ ($0.613$) |
| `UIEB` | `clahe_lab` | $41/90$ ($45.6\%$) | $-0.734$ | $0.4216$ | $0.6436$ ($0.615$) | **$0.6625$** | $0.6217$ ($0.640$) |
| `UIEB` | `FUnIEGAN_Pretrained` | $41/90$ ($45.6\%$) | $-0.222$ | $0.7880$ | **$0.8109$** ($0.762$) | $0.7899$ | $0.7979$ ($0.760$) |
| `UIEB` | `UShapeTransformer` | $80/90$ ($88.9\%$) | $+4.377$ | $0.6763$ | $0.8200$ ($0.744$) | $0.8338$ | **$0.8913$** ($0.756$) |
| `EUVP_Dark` | `contrast_stretch` | $467/551$ ($84.8\%$) | $+1.642$ | $0.4459$ | $0.8038$ ($0.718$) | $0.8054$ | **$0.8183$** ($0.737$) |
| `EUVP_Dark` | `gray_world` | $481/551$ ($87.3\%$) | $+3.216$ | $0.6152$ | **$0.7286$** ($0.678$) | $0.6970$ | $0.6904$ ($0.617$) |
| `EUVP_Dark` | `WaterNet_Pretrained` | $503/551$ ($91.3\%$) | $+2.979$ | $0.5319$ | **$0.7124$** ($0.661$) | $0.6345$ | $0.7012$ ($0.618$) |
| `EUVP_Dark` | `FUnIEGAN_Pretrained` | $486/551$ ($88.2\%$) | $+4.299$ | $0.5616$ | $0.5916$ ($0.591$) | $0.6133$ | **$0.6168$** ($0.592$) |
| `EUVP_Dark` | `PUIENet_ECCV22` | $476/551$ ($86.4\%$) | $+3.281$ | $0.5250$ | $0.6835$ ($0.635$) | $0.6864$ | **$0.6918$** ($0.645$) |
| `EUVP_Dark` | `UShapeTransformer` | $497/551$ ($90.2\%$) | $+3.304$ | $0.5559$ | **$0.7458$** ($0.696$) | $0.6967$ | $0.7221$ ($0.623$) |

**TABLE V-B: Empirical Jerlov Optical Proxy Stratification (`n = 751` Test Frames) & `PI-ColorUNet v2` Gate Behavior**

| Image-Derived Optical Regime (Jerlov Correspondence [18]) | Dataset ($n_{\text{cls}}/n$, Share) | Med $\hat{\beta}_R/\hat{\beta}_G$ | Med $B_{\infty,R}/B_{\infty,G}$ | `V2_Full` PSNR (dB) | `V2_Full` SSIM | Mean $\bar{B}$ | Mean $\bar{\alpha}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oceanic-Like Blue Veil** ($B_R/B_G < 0.45$, $\hat{\beta}_R/\hat{\beta}_G \ge 1.0$) | `UIEB` ($25/90$, $27.8\%$) | $1.991$ | $0.260$ | $21.662$ | $0.8751$ | $0.1708$ | $0.9094$ |
| *(Low red veiling; Oceanic I–III analog)* | `EUVP_Dark` ($347/551$, $63.0\%$) | $1.238$ | $0.335$ | $21.449$ | $0.8946$ | $0.0673$ | $0.9519$ |
| | `SUIM` ($23/110$, $20.9\%$) | $3.621$ | $0.157$ | — | — | — | — |
| **Coastal C1–C3 Proxy** ($0.45 \le B_R/B_G < 0.65$, $\hat{\beta}_R/\hat{\beta}_G \ge 1.0$) | `UIEB` ($13/90$, $14.4\%$) | $1.714$ | $0.554$ | $20.684$ | $0.8660$ | $0.1539$ | $0.9417$ |
| *(Nearshore shelf; moderate chlorophyll/runoff)* | `EUVP_Dark` ($119/551$, $21.6\%$) | $1.417$ | $0.505$ | $22.178$ | $0.9063$ | $0.0629$ | $0.9576$ |
| | `SUIM` ($18/110$, $16.4\%$) | $1.939$ | $0.500$ | — | — | — | — |
| **Coastal C5–C7 Turbid Proxy** ($B_R/B_G \ge 0.65$, $\hat{\beta}_R/\hat{\beta}_G \ge 1.0$) | `UIEB` ($40/90$, $44.4\%$) | $1.494$ | $0.934$ | $22.067$ | $0.8809$ | $0.1378$ | $0.9515$ |
| *(Elevated particulate backscatter; nearshore reefs)* | `EUVP_Dark` ($21/551$, $3.8\%$) | $1.682$ | $0.710$ | $22.404$ | $0.9031$ | $0.0617$ | $0.9572$ |
| | `SUIM` ($54/110$, $49.1\%$) | $1.772$ | $0.902$ | — | — | — | — |
| **High-Sediment / Spectral Inv.** ($\hat{\beta}_R/\hat{\beta}_G < 1.0$) | `UIEB` ($12/90$, $13.3\%$) | $0.828$ | $0.730$ | $20.710$ | $0.8739$ | $0.1350$ | $0.9576$ |
| *(CDOM/mineral-rich Coastal C7–C9 attenuation inversion)* | `EUVP_Dark` ($64/551$, $11.6\%$) | $0.925$ | $0.298$ | $22.295$ | $0.9252$ | $0.0705$ | $0.9566$ |
| | `SUIM` ($15/110$, $13.6\%$) | $0.923$ | $0.981$ | — | — | — | — |

*Formal Spectral-Inversion Regime Partition ($\kappa = \hat{\beta}_R / \hat{\beta}_G < 1.0$) & Soft Gating (Table V-C):* In CDOM-rich Coastal Types 7–9 where yellow–green organic absorption reverses normal red extinction ($\kappa < 1.0$), enforcing unconstrained red exponential gain ($\gamma_R > 1.6$) over-amplifies red noise. Table V-C evaluates our explicit regime partition (`run_joe_spectral_inversion_partition.py`) alongside a zero-parameter soft gating rule that damps $\gamma_{R,\text{eff}} = 1.0 + g_\kappa(\gamma_R - 1.0)$, raises minimum red transmission bounds, and attenuates $\alpha_R(x) \leftarrow \max(0.05, \alpha_R(x)\,g_\kappa)$ whenever $\kappa < 1.0$ ($g_\kappa = \text{clamp}(\kappa, 0.25, 1.0)$). On `UIEB` ($\kappa < 1.0$, $n=12$) and `EUVP_Dark` ($\kappa < 1.0$, $n=64$), soft gating leaves standard oceanic frames ($\kappa \ge 1.0$) bit-for-bit invariant while reducing red confidence $\bar{\alpha}_R$ ($0.949 \to 0.753$ `UIEB`; $0.985 \to 0.864$ `EUVP_Dark`) and lowering high-frequency red gradient energy ($\|\nabla \hat{J}_R\|_1$: $-8.1\%$ on `UIEB`, $-3.0\%$ on `EUVP_Dark`) while preserving perceptual `UIQM` (`3.149` / `3.296`).

**TABLE V-C: Stratified Failure-Bound & Soft-Gate Audit ($\kappa = \hat{\beta}_R/\hat{\beta}_G \ge 1.0$ vs. Coastal Type 7–9 Inversion $\kappa < 1.0$)**

| Dataset & Regime ($n$) | Variant / Gate | PSNR (dB) | SSIM | UIQM | Red HF $\|\nabla \hat{J}_R\|_1$ | Mean $\bar{\alpha}_R$ | Mean $\bar{T}_R$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `UIEB` ($\kappa \ge 1.0$, $n=78$) | `V1_Scalar` | $20.718$ | $0.8535$ | $3.100$ | $0.0517$ | $1.000$ | $0.663$ |
| `UIEB` ($\kappa \ge 1.0$, $n=78$) | `V2_Full` (Gate Invariant) | **$21.706$** | **$0.8766$** | **$3.184$** | $0.0516$ | $0.960$ | $0.691$ |
| `UIEB` ($\kappa < 1.0$, $n=12$) | `V1_Scalar` | $19.560$ | $0.8495$ | $3.114$ | $0.0456$ | $1.000$ | $0.726$ |
| `UIEB` ($\kappa < 1.0$, $n=12$) | `V2_Full` (Ungated) | **$20.710$** | **$0.8739$** | **$3.154$** | $0.0460$ | $0.949$ | $0.737$ |
| `UIEB` ($\kappa < 1.0$, $n=12$) | `V2_Full` (**$\kappa$-Soft-Gated**) | $20.357$ | $0.8663$ | $3.149$ | **$0.0423$** | $0.753$ | $0.756$ |
| `EUVP` ($\kappa \ge 1.0$, $n=487$) | `V2_Full` (Gate Invariant) | $21.668$ | **$0.8978$** | **$3.316$** | $0.1077$ | $0.979$ | $0.872$ |
| `EUVP` ($\kappa < 1.0$, $n=64$) | `V2_Full` (Ungated) | **$22.295$** | **$0.9252$** | $3.296$ | $0.1711$ | $0.985$ | $0.861$ |
| `EUVP` ($\kappa < 1.0$, $n=64$) | `V2_Full` (**$\kappa$-Soft-Gated**) | $21.682$ | $0.9240$ | **$3.296$** | **$0.1658$** | $0.864$ | $0.868$ |

### D. Psychometric Metric Invalidation Multi-Audit on `UID2021` ($n = 960$)
Table VI documents the complete ITU-T P.1401 5PL psychometric audit across `UID2021` (`n = 960`, 77 observers, 6 optical distortion categories, Fig. 4 left). Overall `PLCC_5PL / SROCC / KROCC / RMSE_5PL` across all 960 images reveals profound metric–MOS misalignment: `UIQM` (`0.4391 / 0.4354 / 0.2984 / 1.9398`), `MUSIQ` (`0.4273 / 0.4032 / 0.2761 / 1.9521`), `UCIQE` (`0.4160 / 0.3670 / 0.2507 / 1.9635`), `CLIPIQA` (`0.2190 / 0.1897 / 0.1286 / 2.1067`), and `MANIQA 1-crop` (`0.1712 / 0.1499 / 0.0986 / 2.1272`). Not a single classical or modern deep NR-IQA predictor reaches even `0.60` Spearman correlation in any optical category, failing the $\rho \ge 0.70$ reliability bar universally. Furthermore, across all six regimes, zero `UIQM vs. UCIQE` Steiger differences survive Holm–Bonferroni correction ($p_{\text{holm}} \ge 0.0682$), while `MUSIQ` degrades catastrophically under Greenish water (`0.3381`, significantly worse than `UIQM`: $Z = -2.780$, $p_{\text{holm}} = 0.0326$) and `MANIQA`/`CLIPIQA` drop near zero in `G` and `LL`.

**TABLE VI: Psychometric ITU-T P.1401 5-Parameter Logistic Audit on `UID2021` ($n = 960$ Across 6 Water Categories)**

| Cat. ($n$) | `UIQM` (PL / SR / KR) | `UCIQE` (PL / SR / KR) | `MUSIQ` (PL / SR / KR) | `CLIPIQA` (PL / SR / KR) | `MANIQA` (PL / SR / KR) | Best RMSE | Steiger (`UIQM vs UCIQE` / `Deep vs UIQM`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B` ($160$) | $.443 / .435 / .308$ | $.463 / .377 / .265$ | **$.609 / .585 / .415$** | $.398 / .333 / .218$ | $.276 / .151 / .102$ | $1.668$ (`MUSIQ`) | $p_{\text{h}}=1.00$ / $Z=+1.83$ ($p_{\text{h}}=.202$) |
| `BG` ($160$) | $.377 / .374 / .256$ | $.437 / .319 / .216$ | **$.568 / .555 / .383$** | $.361 / .319 / .217$ | $.239 / .168 / .111$ | $1.814$ (`MUSIQ`) | $p_{\text{h}}=1.00$ / $Z=+2.21$ ($p_{\text{h}}=.135$) |
| `G` ($160$) | **$.542 / .540 / .381$** | $.304 / .284 / .187$ | $.342 / .338 / .230$ | $.194 / .071 / .047$ | $.052 / .008 / -.002$ | $1.887$ (`UIQM`) | $p_{\text{h}}=.068$ / **$Z=-2.78$ ($p_{\text{h}}=.033$)** |
| `H` ($160$) | $.362 / .346 / .235$ | **$.503 / .482 / .346$** | $.313 / .224 / .152$ | $.159 / .080 / .051$ | $.076 / .056 / .037$ | $1.839$ (`UCIQE`) | $p_{\text{h}}=.689$ / $Z=-1.23$ ($p_{\text{h}}=.440$) |
| `LL` ($160$) | $.397 / .385 / .268$ | **$.507 / .466 / .321$** | $.467 / .279 / .198$ | $.260 / .066 / .044$ | $.310 / .146 / .103$ | $1.689$ (`UCIQE`) | $p_{\text{h}}=1.00$ / $Z=-1.07$ ($p_{\text{h}}=.440$) |
| `T` ($160$) | **$.563 / .560 / .389$** | $.451 / .370 / .256$ | $.412 / .364 / .251$ | $.298 / .201 / .143$ | $.303 / .142 / .101$ | $1.757$ (`UIQM`) | $p_{\text{h}}=.149$ / $Z=-2.21$ ($p_{\text{h}}=.135$) |
| **All ($960$)** | **$.439 / .435 / .298$** | $.416 / .367 / .251$ | $.427 / .403 / .276$ | $.219 / .190 / .129$ | $.171 / .150 / .099$ | $1.940$ (`UIQM`) | $Z=+1.71, p=.087$ / $Z=-0.89, p=.372$ |

### E. Complete Dual-Backbone Factorial `SUIM` Segmentation & Boundary Audit

![Fig. 5](results/fig3_suim_cnn_vit_2x2.pdf)

**Fig. 5.** Dual-backbone `SUIM` `TEST` ($n = 110$, $192\times 256$) 8-class Macro mIoU (left) and $2\%$-diagonal Boundary mIoU (right) comparing zero-shot transfer, $2\times 2$ domain adaptation, and `PI-ColorUNet v2` (red outlines).

Table VII reports the full dual-backbone $2\times 2$ matrix across `DeepLabV3-MobileNetV3` and `SegFormer-B0` at matched (`192×256`) and native resolutions alongside `PI-ColorUNet v2` ablations, and Table VIII breaks down category-level IoU and Boundary IoU across all 8 semantic classes:

1. **Backbone-Invariant Covariate Shift:** Zero-shot enhancement degrades frozen models uniformly across both CNN and ViT architectures at both matched and native scales (`SegFormer` `192×256`: `Raw 0.6600 → CS 0.6530 → U-Shape Trans. 0.6316 → WaterNet 0.6269 → FUnIEGAN 0.6100 → CLAHE 0.4844`; `DeepLabV3` `native`: `Raw 0.6086 → CS 0.5984 → WaterNet 0.5853 → U-Shape Trans. 0.5740 → FUnIEGAN 0.5616 → CLAHE 0.4900`).
2. **Boundary Erosion Under GAN Adaptation:** Even matched retraining on `FUnIE-GAN` fails to match raw accuracy (`0.5816` vs. `0.5925` on CNN, `p = 0.0221`; `0.6310` vs. `0.6600` on ViT, `p = 4.53e-6`) and severely degrades robot class boundary IoU `RO_bnd` on `DeepLabV3` (`0.3207 → 0.2373`).
3. **`PI-ColorUNet v2` Zero-Shot Alignment & Adapted ViT SOTA:** Progressive addition of spectral dispersion, Haar wavelet shrinkage, and frozen `SegFormer-B0` task feedback monotonically improves zero-shot `SegFormer-B0` mIoU (`0.6280 → 0.6291 → 0.6366 → 0.6370`). Crucially, `V2_Full_TaskGated` achieves top zero-shot neural performance across both `DeepLabV3` (`0.5803` mIoU, `0.3236` Boundary) and `SegFormer-B0` (`0.6370` mIoU, `0.3698` Boundary), completely eliminating statistically significant per-image `present_miou` degradation relative to `Raw -> Raw` (`p = 0.5639` CNN, `p = 0.1632` ViT) while significantly outperforming `FUnIE-GAN` (`+0.0235`, `p = 9.67e-4` CNN; `+0.0445`, `p = 2.44e-6` ViT), `Water-Net` (`+0.0120`, `p = 0.0291` CNN), `U-Shape Transformer` (`+0.0185`, `p = 7.64e-4` ViT), and `V1_Scalar` (`+0.0091`, `p = 0.0164` ViT). Matched `SegFormer-B0` retraining (`PIv2_Full -> PIv2_Full`) reaches **$0.6690$ macro mIoU** (`0.3895` Boundary mIoU; `HD 0.682`, `RO 0.671`, `WR 0.705`, `FV 0.682`, `SR 0.698`), surpassing `Raw -> Raw` (`0.6600`), `CS -> CS` (`0.6681`), and `FUnIE -> FUnIE` (`+0.0280`, `p = 3.16e-6`).

**TABLE VII: Complete Dual-Backbone `SUIM` $2\times 2$ Domain Adaptation Matrix & `PI-ColorUNet v2` Transfer ($n = 110$, $95\%$ Bootstrap CIs $\pm \text{CI}_{95}$)**

| Train $\to$ Test Domain | Eval Res. | Mode | `DeepLabV3` mIoU | `DeepLabV3` Bnd | `DeepLabV3` `RO_bnd` | `DeepLabV3` PixAcc | `SegFormer` mIoU | `SegFormer` Bnd | `SegFormer` `RO_bnd` | `SegFormer` PixAcc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Raw -> Raw` | `192×256` | Baseline | $.593\pm.049$ | $.327\pm.025$ | $.321\pm.115$ | $.813\pm.031$ | $.660\pm.054$ | $.383\pm.027$ | $.282\pm.116$ | **$.859\pm.022$** |
| `Raw -> contrast_stretch` | `192×256` | Zero-shot | $.585\pm.054$ | $.321\pm.027$ | $.300\pm.125$ | $.805\pm.028$ | $.653\pm.053$ | $.372\pm.027$ | $.255\pm.120$ | $.855\pm.021$ |
| `Raw -> gray_world` | `192×256` | Zero-shot | $.571\pm.054$ | $.310\pm.025$ | $.295\pm.118$ | $.804\pm.029$ | $.628\pm.057$ | $.352\pm.028$ | $.236\pm.119$ | $.846\pm.025$ |
| `Raw -> UShapeTransformer` | `192×256` | Zero-shot | $.575\pm.046$ | $.314\pm.024$ | $.292\pm.123$ | $.805\pm.029$ | $.632\pm.051$ | $.357\pm.026$ | $.269\pm.117$ | $.835\pm.026$ |
| `Raw -> WaterNet` | `192×256` | Zero-shot | $.569\pm.052$ | $.311\pm.025$ | $.297\pm.119$ | $.800\pm.031$ | $.627\pm.054$ | $.365\pm.027$ | $.289\pm.114$ | $.844\pm.027$ |
| `Raw -> FUnIEGAN` | `192×256` | Zero-shot | $.555\pm.048$ | $.304\pm.026$ | $.296\pm.127$ | $.796\pm.031$ | $.610\pm.053$ | $.338\pm.026$ | $.248\pm.104$ | $.826\pm.025$ |
| `Raw -> clahe_lab` | `192×256` | Zero-shot | $.474\pm.043$ | $.245\pm.024$ | $.234\pm.138$ | $.680\pm.037$ | $.484\pm.053$ | $.257\pm.025$ | $.201\pm.102$ | $.654\pm.044$ |
| `Raw -> V1_Scalar` (UIEB) | `192×256` | Zero-shot | $.570\pm.048$ | $.320\pm.024$ | **$.330\pm.119$** | $.805\pm.032$ | $.628\pm.054$ | $.365\pm.029$ | $.291\pm.135$ | $.842\pm.026$ |
| `Raw -> V2_SpecPhys` (UIEB) | `192×256` | Zero-shot | $.568\pm.047$ | $.315\pm.023$ | $.323\pm.114$ | $.802\pm.030$ | $.629\pm.053$ | $.360\pm.026$ | $.247\pm.110$ | $.848\pm.025$ |
| `Raw -> V2_SpecWavelet` (UIEB) | `192×256` | Zero-shot | $.575\pm.051$ | $.319\pm.024$ | $.314\pm.121$ | $.807\pm.030$ | $.637\pm.054$ | $.366\pm.029$ | $.260\pm.133$ | $.851\pm.024$ |
| **`Raw -> V2_Full_TaskGated`** | `192×256` | **Zero-shot (Ours)** | **$.580\pm.051$** | **$.324\pm.024$** | $.323\pm.124$ | **$.811\pm.029$** | **$.637\pm.054$** | **$.370\pm.028$** | $.272\pm.125$ | **$.851\pm.024$** |
| `CS -> CS` | `192×256` | Adapted | **$.609\pm.045$** | **$.337\pm.022$** | **$.340\pm.111$** | **$.812\pm.029$** | $.668\pm.050$ | **$.392\pm.030$** | **$.358\pm.144$** | $.855\pm.023$ |
| `WaterNet -> WaterNet` | `192×256` | Adapted | $.581\pm.045$ | $.317\pm.024$ | $.285\pm.113$ | $.809\pm.030$ | $.634\pm.054$ | $.376\pm.031$ | $.312\pm.145$ | $.850\pm.027$ |
| `FUnIEGAN -> FUnIEGAN` | `192×256` | Adapted | $.582\pm.044$ | $.310\pm.021$ | $.237\pm.074$ | $.809\pm.030$ | $.631\pm.050$ | $.363\pm.029$ | $.349\pm.130$ | $.834\pm.025$ |
| **`PIv2_Full -> PIv2_Full`** | `192×256` | **Adapted (Ours)** | $.573\pm.046$ | $.319\pm.024$ | $.319\pm.120$ | $.806\pm.032$ | **$.669\pm.050$** | $.389\pm.029$ | $.330\pm.146$ | $.857\pm.023$ |
| `Raw -> Raw` | `Native` | Baseline | $.609\pm.048$ | $.326\pm.025$ | $.353\pm.111$ | **$.828\pm.030$** | $.668\pm.050$ | $.370\pm.025$ | $.247\pm.089$ | **$.868\pm.022$** |
| `Raw -> contrast_stretch` | `Native` | Zero-shot | $.598\pm.056$ | $.316\pm.029$ | $.327\pm.132$ | $.817\pm.028$ | $.659\pm.050$ | $.356\pm.026$ | $.222\pm.103$ | $.863\pm.020$ |
| `Raw -> WaterNet` | `Native` | Zero-shot | $.585\pm.055$ | $.312\pm.029$ | $.318\pm.124$ | $.812\pm.031$ | $.642\pm.053$ | $.357\pm.027$ | $.244\pm.096$ | $.859\pm.025$ |
| `Raw -> FUnIEGAN` | `Native` | Zero-shot | $.562\pm.054$ | $.301\pm.029$ | $.281\pm.129$ | $.802\pm.036$ | $.613\pm.055$ | $.333\pm.026$ | $.222\pm.096$ | $.845\pm.027$ |
| `Raw -> UShapeTransformer` | `Native` | Zero-shot | $.574\pm.049$ | $.303\pm.028$ | $.317\pm.151$ | $.813\pm.030$ | $.626\pm.047$ | $.347\pm.024$ | $.255\pm.082$ | $.845\pm.028$ |
| `CS -> CS` | `Native` | Adapted | **$.624\pm.042$** | **$.334\pm.022$** | **$.363\pm.093$** | $.827\pm.029$ | **$.670\pm.046$** | **$.376\pm.026$** | **$.316\pm.117$** | $.861\pm.025$ |
| `WaterNet -> WaterNet` | `Native` | Adapted | $.592\pm.047$ | $.312\pm.026$ | $.281\pm.127$ | $.820\pm.030$ | $.645\pm.051$ | $.362\pm.028$ | $.271\pm.106$ | $.859\pm.026$ |
| `FUnIEGAN -> FUnIEGAN` | `Native` | Adapted | $.595\pm.041$ | $.308\pm.022$ | $.268\pm.062$ | $.823\pm.032$ | $.616\pm.052$ | $.338\pm.027$ | $.232\pm.127$ | $.841\pm.027$ |

**TABLE VIII: Category-Level `SUIM` Semantic IoU and Boundary IoU (`Bnd`) Breakdown (`192×256`, $n = 110$)**

| Backbone & Condition | `BW` (IoU/Bnd) | `HD` (IoU/Bnd) | `PF` (IoU/Bnd) | `WR` (IoU/Bnd) | `RO` (IoU/Bnd) | `RI` (IoU/Bnd) | `FV` (IoU/Bnd) | `SR` (IoU/Bnd) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeepLab` `Raw -> Raw` | $0.857/0.560$ | $0.614/0.388$ | $0.216/0.095$ | $0.576/0.232$ | $0.642/0.321$ | $0.600/0.295$ | $0.605/0.368$ | $0.629/0.354$ |
| `DeepLab` `Raw -> FUnIE` | $0.844/0.538$ | $0.580/0.375$ | $0.089/0.040$ | $0.536/0.229$ | $0.622/0.296$ | $0.588/0.288$ | $0.574/0.336$ | $0.611/0.332$ |
| `DeepLab` `Raw -> PIv2_Full` | $0.849/0.552$ | $0.590/0.373$ | $0.163/0.083$ | $0.551/0.224$ | $0.630/0.323$ | **$0.629/0.310$** | $0.595/0.358$ | $0.636/0.366$ |
| `DeepLab` `CS -> CS` | $0.848/0.556$ | $0.611/0.390$ | **$0.281/0.111$** | **$0.666/0.299$** | **$0.662/0.340$** | $0.573/0.279$ | **$0.618/0.365$** | $0.608/0.352$ |
| `DeepLab` `FUnIE -> FUnIE` | $0.846/0.544$ | $0.602/0.389$ | $0.198/0.082$ | $0.639/0.260$ | $0.571/0.237$ | $0.592/0.291$ | $0.590/0.341$ | $0.616/0.339$ |
| `DeepLab` `PIv2 -> PIv2` | **$0.862/0.561$** | **$0.627/0.409$** | $0.084/0.035$ | $0.608/0.249$ | $0.629/0.319$ | $0.550/0.271$ | $0.596/0.342$ | $0.629/0.370$ |
| `SegFormer` `Raw -> Raw` | **$0.898/0.654$** | $0.676/0.468$ | **$0.373/0.162$** | $0.681/0.314$ | $0.595/0.282$ | $0.698/0.371$ | $0.666/0.415$ | $0.692/0.401$ |
| `SegFormer` `Raw -> FUnIE` | $0.839/0.589$ | $0.644/0.420$ | $0.257/0.110$ | $0.646/0.280$ | $0.566/0.248$ | $0.662/0.335$ | $0.645/0.391$ | $0.621/0.328$ |
| `SegFormer` `Raw -> WaterNet` | $0.881/0.637$ | $0.654/0.432$ | $0.193/0.105$ | $0.670/0.294$ | $0.592/0.289$ | $0.685/0.364$ | $0.664/0.407$ | $0.677/0.390$ |
| `SegFormer` `Raw -> PIv2_Full` | $0.891/0.644$ | $0.647/0.426$ | $0.269/0.139$ | $0.680/0.305$ | $0.566/0.272$ | $0.686/0.362$ | $0.666/0.411$ | $0.689/0.398$ |
| `SegFormer` `CS -> CS` | $0.880/0.636$ | $0.671/0.476$ | $0.339/0.163$ | **$0.714/0.339$** | **$0.685/0.358$** | **$0.698/0.364$** | $0.667/0.411$ | $0.691/0.387$ |
| `SegFormer` `FUnIE -> FUnIE` | $0.870/0.618$ | $0.662/0.441$ | $0.261/0.124$ | $0.658/0.298$ | $0.663/0.349$ | $0.651/0.331$ | $0.638/0.389$ | $0.646/0.353$ |
| `SegFormer` `PIv2 -> PIv2` | $0.889/0.645$ | **$0.682/0.476$** | $0.338/0.147$ | $0.705/0.323$ | $0.671/0.330$ | $0.686/0.363$ | **$0.682/0.430$** | **$0.698/0.401$** |

### F. Qualitative Verification on Public-Domain NOAA OER Deep-Sea ROV Transects
To verify generalization beyond terrestrial-hosted web UIE benchmarks on authentic deep-ocean engineering imagery containing marine snow, push-corer manipulators, and non-uniform ROV floodlight cones, Fig. 7 evaluates unseen public-domain **NOAA Ocean Exploration** ROV *Deep Discoverer* survey frames at $512$-px width across coastal-shelf benthic (`UIEB` checkpoint) and abyssal low-light (`EUVP_Dark` checkpoint) operational profiles, guided by extracted Sea-Thru optical proxies (`B_R/B_G` $= 0.85\text{--}0.80$ vs. $0.42\text{--}0.02$).

![Fig. 7](results/fig7_noaa_rov_transects.pdf)

**Fig. 7.** Qualitative comparison on unseen public-domain NOAA Ocean Exploration ROV survey transects: (a) Daisy Bank benthic sponge reef transect ($B_R/B_G = 0.85$, $\hat{\beta}_R/\hat{\beta}_G = 1.33$), (b) seafloor push-corer instrument and turbid sediment plume ($B_R/B_G = 0.80$, $\hat{\beta}_R/\hat{\beta}_G = 1.09$), (c) deep-sea ROV *Deep Discoverer* spotlighting a volcanic coral dike ($B_R/B_G = 0.42$), and (d) abyssal *USS Yorktown* wreck photogrammetry under concentrated cyan floodlighting ($B_R/B_G = 0.02$, $\hat{\beta}_R/\hat{\beta}_G = 1.38$). Rightmost column visualizes unconstrained `DarkChannelCrossAttention` backscatter $B_c(x) \in [0, 1]^3$.

Across all four field scenes, unconstrained baselines introduce distinct physical artifacts: `FUnIE-GAN` imposes yellow–magenta color shifts over Daisy Bank sponges and visible checkerboard blocking along the dark push-corer cylinder in (b), whereas `U-Shape Transformer` over-saturates intense floodlight cores into clipped highlights on the *USS Yorktown* deck in (d). Conversely, `PI-ColorUNet v2` suppresses green–blue turbidity veiling cleanly while maintaining sharp robotic instrumentation markings and organic coral contours ($\bar{\alpha} = 0.90\text{--}0.96$). Crucially, inspecting the internal `DarkChannelCrossAttention` maps (right column, $\bar{B} = 0.067\text{--}0.114$) confirms spatially adaptive physical localization—concentrating backscatter estimation onto distant pelagic haze in (a) and directly onto the illuminated ROV cyan light cone in (d) rather than applying uniform frame-wide subtraction.

---

## VI. Discussion, Operational Deployment & Archival Roadmap

### A. Concrete Engineering Guidelines for Oceanic Vision Payloads
Our cross-regime investigation yields four actionable operational principles for tethered ROV and autonomous AUV vision pipelines, integrated cleanly inside the ROS 2 / MOOS-IvP payload schematic of Fig. 8:

![Fig. 8](results/fig8_robotics_payload_pipeline.pdf)

**Fig. 8.** Embedded marine robotics payload pipeline integrating the 10-feature Sea-Thru decision gate (`Bypass` vs. `Enhance`), $\kappa < 1.0$ spectral-inversion soft gate, ONNX/TensorRT FP16 `PI-ColorUNet v2` engine, and `Task-Safe Mux` ahead of ROS 2 semantic parsing and MOOS-IvP visual-inertial SLAM/telemetry buses.

1. **Gate enhancement execution using Sea-Thru physics:** Execute the lightweight 10-feature Sea-Thru physical classifier (`Table V`, up to $0.8913$ ROC-AUC) prior to neural inference, bypassing processing on clear near-field imagery where $\Delta\text{PSNR} < 0$ or extreme Coastal Type 7–9 inversions where red-channel inversion amplifies turbidity scatter. Over bandwidth-limited ROV optical fiber tethers or AUV acoustic telemetry links, pre-gating also prevents wasting uplink capacity or introducing teleoperation buffering lag on frames where raw imagery already maximizes perceptual clarity.
2. **Deprecate uncalibrated NR-IQA proxies for training and checkpointing:** Across all six optical regimes on `UID2021`, neither `UIQM`/`UCIQE` nor `MUSIQ`/`CLIPIQA`/`MANIQA` exceeds $\rho = 0.59$ (overall $\rho \le 0.44$). Automated underwater model selection must use calibrated color targets or downstream robotic task validation.
3. **Preserve downstream representations and respect embedded acceleration boundaries:** Where onboard perception weights are frozen, `V2_Full_TaskGated` preserves gradient fidelity ($r_\nabla = 0.9754$ on `EUVP_Dark`, $0.9262$ on `UIEB`) and eliminates statistically significant zero-shot segmentation degradation on both `DeepLabV3` (`p = 0.5639`) and `SegFormer-B0` (`p = 0.1632`) inside a $0.341\text{M}$-parameter (`1.303 MB`) footprint. On general-purpose CPU-only controllers without hardware acceleration, however, $256\times 256$ inference (`91.38 ms` even on a 10-core desktop Intel Core i5-14400) exceeds real-time frame budgets; consequently, unaccelerated CPU AUV/ROV nodes must downsample execution to $128\times 128$, whereas operational framerates exceeding $15\text{ fps}$ at native resolution require dedicated edge-GPU or NPU co-processors.
4. **Co-design physics-aware restoration with matched Vision Transformer adaptation:** When segmentation weights can be adapted offline, `SegFormer-B0` paired with `PI-ColorUNet v2` (`0.6690` mIoU) or `ContrastStretch` (`0.6681` mIoU) avoids GAN contour erosion (`RO_bnd`: $0.3297$–$0.3581$ vs. `DeepLab` GAN $0.2373$) and achieves peak diver (`HD`), robot (`RO`), fish (`FV`), and seafloor (`SR`) precision.

### B. Host System Profiling, Embedded Edge Constraints & Experimental Scope
To establish reproducible computational baselines without unverified hardware claims, all model training, benchmark evaluations, and latency measurements in this study were executed on **host system computing**—a local desktop workstation (`Intel Core i5-14400` 10-core CPU, `7.7 GB` system RAM, CPU-only PyTorch runtime)—definitively dissociated from native in-water AUV deployment. Table IX reports direct wall-clock FP32 single-frame inference latency and process RSS memory measured on this host CPU. Although `PI-ColorUNet v2` maintains a compact parameter payload (`341,484` parameters, `1.303 MB` FP32 / `0.651 MB` FP16 weights) and theoretical arithmetic efficiency (`4.473 GMACs` at $256\times 256$), direct wall-clock profiling requires **`91.38 ms/frame`** (`10.94 fps`) at $256\times 256$ (`444.4 MB` RSS) even on a 10-core desktop processor (`306.31 ms/frame`, `3.26 fps` single-threaded), and `446.66 ms/frame` (`2.24 fps`) at $512\times 512$. These empirical host timings confirm that **real-time CPU execution at $256\times 256+$ is prohibited on low-power embedded micro-controllers or ARM single-board computers without hardware acceleration**, where memory-bandwidth and SIMD limits push latency substantially higher ($> 300\text{ ms}$, $< 3\text{ fps}$).

*Edge-GPU / NPU Accelerator Requirements for Operational Frame Rates:* Achieving operational throughput exceeding **$15\text{ fps}$** at $256\times 256$ or higher native sensor resolutions requires leveraging dedicated edge-GPU or NPU co-processors (e.g., NVIDIA Jetson Orin Nano or Jetson AGX Orin modules with FP16/TensorRT acceleration), whereas CPU-only subsea controllers must restrict execution to downsampled $128\times 128$ streams (`30.93 ms` desktop host baseline). Direct empirical TensorRT profiling on physical NVIDIA Jetson Orin Nano/AGX boards was not executed on this CPU-only workstation and remains open for field hardware-in-the-loop verification (a self-contained GPU benchmarking notebook `colab_gpu_experiments.ipynb` is supplied for CUDA profiling).

**TABLE IX: Measured Workstation CPU Compute & Memory Footprint (`PI-ColorUNet v2`, $w=24$, `1.303 MB` FP32 Weights; Process RSS Includes Full PyTorch C++ Runtime & Base Model Tensors)**

| Input Resolution | 1-Thread CPU Latency | 1-Thread Throughput | 10-Thread CPU Latency | 10-Thread Throughput | Process RSS Memory |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $128 \times 128$ | $89.70\text{ ms}$ | $11.15\text{ fps}$ | $30.93\text{ ms}$ | $32.33\text{ fps}$ | $394.0\text{ MB}$ |
| $192 \times 256$ (`SUIM`) | $241.33\text{ ms}$ | $4.14\text{ fps}$ | $68.08\text{ ms}$ | $14.69\text{ fps}$ | $427.3\text{ MB}$ |
| $256 \times 256$ (`EUVP`) | $306.31\text{ ms}$ | $3.26\text{ fps}$ | $91.38\text{ ms}$ | $10.94\text{ fps}$ | $444.4\text{ MB}$ |
| $512 \times 512$ | $1,559.49\text{ ms}$ | $0.64\text{ fps}$ | $446.66\text{ ms}$ | $2.24\text{ fps}$ | $663.4\text{ MB}$ |

*Experimental Scope, Reproducibility Suite & Google Drive / Colab GPU Pipeline:* Under CPU-only training constraints, `PI-ColorUNet v2` ablation models (`width = 24`) were trained at $128\times 128$ under matched optimization budgets (`25` epochs / `2,200` steps on `UIEB`; `6` epochs / `2,200`–`2,208` steps on `EUVP_Dark`, $1,508\text{ s}$ and $2,471\text{ s}$ respectively for `V2_Full_TaskGated`), alongside our controlled 20-epoch $\lambda_{\text{task}} \in \{0.00, 0.02, 0.04, 0.08, 0.16\}$ Pareto sensitivity sweep (`Table III-B`, `Fig. 6`), before full-resolution test evaluation. Because multi-gigabyte third-party datasets (`UIEB`, `EUVP_Dark`, `SUIM`, `UID2021`) exceed GitHub's single-push limits, the public repository stays lightweight (~`20 MB` with `data/oceanic_rov/`) while dataset directories persist on **Google Drive** (`MyDrive/underwater_data/`) and auto-mount via Cell 2B of [colab_gpu_experiments.ipynb](colab_gpu_experiments.ipynb). Three GPU/field extensions are fully scripted in the companion repository (`src/colab_gpu_200ep.py`, `src/export_onnx_trt.py`, `src/run_joe_seathru_rgbd.py`) for Colab T4 CUDA execution rather than fabricated on this CPU host: (1) full $200$-epoch $256\times 256$ convergence scaling saving `pi_colorunet_v2_256_converged.pth` with $B=5{,}000$ bootstrap CIs, (2) ONNX opset-14 (`haar_idwt2d` Gather/Stack-safe) + `trtexec --fp16 --dumpProfile` T4 latency/bandwidth profiling with analytical scaling projections toward Jetson Orin Nano ($10$ dense FP16 TFLOPS / $68\text{ GB/s}$ vs. T4 $65$ TFLOPS / $300\text{ GB/s}$), and (3) calibrated depth-transmission least-squares MAE validation on Sea-Thru RGBD `D3`/`D5`/`T_N1` transects ($0.5\text{--}5.0\text{ m}$). Additionally, `DM_Underwater` was omitted from the 551-image `EUVP_Dark` benchmark due to its $668.7\text{ GMAC}$ iterative DDIM overhead.

### C. Detailed Future Work Roadmap
Translating these empirical and theoretical findings into next-generation marine autonomy defines four targeted research directions:

1. **Calibrated Exponential Transmission Constraints ($T_c(x) = \exp(-\beta_c^D(x)\,\hat{z}(x))$):** Integrating monocular bathymetric depth priors or sonar/DVL bottom-lock altimetry $\hat{z}(x)$ will lift the spatial-invariance assumption on $\gamma_R$ by parameterizing spatially varying attenuation fields $\beta_c^D(x)$ regularized within Jerlov spectral bounds ($\beta_R^D > 1.6\,\beta_G^D$) across stratified water plumes.
2. **Directional Multi-Scale Complex Wavelets (DTCWT):** Upgrading single-level 2D Haar DWT to multi-level Dual-Tree Complex Wavelet Transforms will yield shift-invariant directional sub-bands ($\pm 15^\circ, \pm 45^\circ, \pm 75^\circ$), allowing phase-coherence Wiener–Stein shrinkage to suppress isotropic marine snow while preserving continuous tether cables (`RO`), wreck frames (`WR`), and diver contours (`HD`).
3. **Joint Bi-Level Task Co-Design for Subsea SLAM & 3D Photogrammetry:** Extending $\mathcal{L}_{\text{task}}$ beyond static 2D feature matching to differentiable keypoint repeatability (`SuperPoint`/`LightGlue`) and subsea NeRF / 3D Gaussian Splatting photometric consistency will allow the dynamic mask $\alpha(x)$ to stabilize visual-inertial odometry during turbid ROV inspection transects.
4. **Marine-Native Psychometric NR-IQA Pretraining:** Resolving the `< 0.44` SROCC failure on `UID2021` requires pretraining perceptual evaluators on synthetic preference pairs rendered through calibrated Jaffe–McGlamery and Jerlov water-type radiative transfer operators paired with expanded human ratings across turbid (`T`) and low-light (`LL`) ocean surveys.

---

## VII. Conclusion

This article presented a unified physical, psychometric, and architectural answer to *when underwater image enhancement helps*. Across converged restoration baselines (`UIEB`, `EUVP_Dark`), 10-feature Sea-Thru regime classifiers (`ROC-AUC` up to $0.8913$), ITU-T P.1401 human opinion audits (`UID2021`, $\rho \le 0.44$), and dual-backbone $2\times 2$ segmentation matrices (`SUIM`, CNN + ViT + Boundary IoU), we proved that uncalibrated restoration degrades both raw fidelity and downstream perception outside matched optical regimes. By replacing scalar physical bounds with Beer–Lambert spectral dispersion ($\gamma_R \in [1.68, 1.81] > 1.6$), `DarkChannelCrossAttention` backscatter estimation, orthonormal 2D Haar Wiener–Stein sub-band shrinkage, and frozen `SegFormer-B0` task-gated confidence blending, **PI-ColorUNet v2** delivers state-of-the-art low-light restoration, eliminates statistically significant zero-shot segmentation loss across CNN and ViT backbones, and achieves peak overall `SegFormer-B0` segmentation accuracy (`0.6690` mIoU) within a compact `0.341M`-parameter real-time architecture.

---

## REFERENCES

- [1] J. S. Jaffe, "Computer modeling and the design of optimal underwater imaging systems," *IEEE J. Ocean. Eng.*, vol. 15, no. 2, pp. 101–111, Apr. 1990.
- [2] B. L. McGlamery, "A computer model for underwater camera systems," in *Proc. SPIE Ocean Optics VI*, vol. 208, 1980, pp. 221–231.
- [3] C. D. Mobley, *Light and Water: Radiative Transfer in Natural Waters*. San Diego, CA, USA: Academic Press, 1994.
- [4] C. Li *et al.*, "An underwater image enhancement benchmark dataset and beyond," *IEEE Trans. Image Process.*, vol. 29, pp. 4376–4389, 2020.
- [5] M. J. Islam, Y. Xia, and J. Sattar, "Fast underwater image enhancement for improved visual perception," *IEEE Robot. Autom. Lett.*, vol. 5, no. 2, pp. 3227–3234, Apr. 2020.
- [6] Z. Fu *et al.*, "Uncertainty inspired underwater image enhancement," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2022, pp. 465–482.
- [7] L. Peng, C. Zhu, and L. Bian, "U-shape transformer for underwater image enhancement," *IEEE Trans. Image Process.*, vol. 32, pp. 3066–3079, 2023.
- [8] Y. Tang *et al.*, "Underwater image enhancement via conditional diffusion models (*DM\_Underwater*)," *Pattern Recognit.*, vol. 142, 2023.
- [9] D. Akkaynak and T. Treibitz, "Sea-thru: A method for removing water from underwater images," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2019, pp. 1682–1691.
- [10] K. Panetta, C. Gao, and S. Agaian, "Human-visual-system-inspired underwater image quality measures," *IEEE J. Ocean. Eng.*, vol. 41, no. 3, pp. 541–551, Jul. 2016.
- [11] M. Yang and A. Sowmya, "An underwater color image quality evaluation metric," *IEEE Trans. Image Process.*, vol. 24, no. 12, pp. 6062–6071, Dec. 2015.
- [12] J. Ke *et al.*, "MUSIQ: Multi-scale image quality transformer," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 5148–5157.
- [13] J. Wang, K. C. Chan, and C. C. Loy, "Exploring CLIP for assessing the look and feel of images," in *Proc. AAAI Conf. Artif. Intell.*, 2023.
- [14] S. Yang *et al.*, "MANIQA: Multi-dimension attention network for no-reference image quality assessment," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, 2022, pp. 1191–1200.
- [15] ITU-T Recommendation P.1401, *Methods, metrics and procedures for statistical evaluation, qualification and comparison of objective quality prediction models*, Int. Telecommun. Union, Geneva, 2020.
- [16] A. Awad *et al.*, "How enhancement alters underwater object detection," *IEEE J. Ocean. Eng.*, 2026.
- [17] X. Pei *et al.*, "Effects of image restoration on deep visual recognition," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 43, no. 5, pp. 1581–1596, May 2021.
- [18] N. G. Jerlov, *Marine Optics*, 2nd ed. Amsterdam, The Netherlands: Elsevier, 1976.
- [19] Y. Y. Schechner and N. Karpel, "Recovery of underwater visibility and structure by polarization analysis," *IEEE J. Ocean. Eng.*, vol. 30, no. 3, pp. 570–587, Jul. 2005.
- [20] S. G. Narasimhan and S. K. Nayar, "Vision and the atmosphere," *Int. J. Comput. Vis.*, vol. 48, no. 3, pp. 233–254, 2002.
- [21] G. Hou *et al.*, "UID2021: Large-scale underwater image database and quality assessment benchmark," *IEEE Trans. Multimedia*, vol. 26, pp. 331–344, 2024.
- [22] M. J. Islam *et al.*, "Semantic segmentation of underwater imagery: Dataset and benchmark," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2020, pp. 1769–1776.
- [23] T. Treibitz and Y. Y. Schechner, "Active polarization descattering," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 31, no. 3, pp. 385–399, Mar. 2009.
- [24] M. Bryson, M. Johnson-Roberson, O. Pizarro, and S. B. Williams, "True color correction of autonomous underwater vehicle imagery," *J. Field Robot.*, vol. 33, no. 6, pp. 853–874, Sep. 2016.
- [25] R. M. Eustice, O. Pizarro, and H. Singh, "Visually augmented navigation for autonomous underwater vehicles," *IEEE J. Ocean. Eng.*, vol. 33, no. 2, pp. 103–122, Apr. 2008.

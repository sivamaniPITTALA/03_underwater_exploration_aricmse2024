"""Format Table II and Table VII Markdown rows with exact 95% bootstrap confidence intervals."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    t2 = json.loads((ROOT / "results/joe_table2_cis.json").read_text(encoding="utf-8"))
    t7 = json.loads((ROOT / "results/joe_table7_cis.json").read_text(encoding="utf-8"))

    print("=== TABLE II ROWS (mean ± 95% bootstrap half-CI) ===")
    models = [
        ("raw_identity", "`raw_identity`", "—", "—"),
        ("contrast_stretch", "`contrast_stretch`", "—", "—"),
        ("gray_world", "`gray_world`", "—", "—"),
        ("clahe_lab", "`clahe_lab`", "—", "—"),
        ("WaterNet_Pretrained", "`WaterNet_Pretrained` [4]", "$1.091\\text{M}$", "$71.423$"),
        ("FUnIEGAN_Pretrained", "`FUnIEGAN_Pretrained` [5]", "$7.020\\text{M}$", "$3.582$"),
        ("PUIENet_ECCV22", "`PUIENet_ECCV22` [6]", "$1.401\\text{M}$", "$23.379$"),
        ("UShapeTransformer_TIP23", "`UShapeTransformer` [7]", "$31.590\\text{M}$", "$26.031$"),
        ("DM_Underwater_Diff", "`DM_Underwater` [8]", "$10.706\\text{M}$", "$668.734$"),
        ("V2_Full_TaskGated", "**PI-ColorUNet v2 (Full)**", "**$0.341\\text{M}$**", "**$4.473$**"),
    ]
    for k, disp, p, g in models:
        u = t2["UIEB"][k]
        e = t2["EUVP_Dark"].get(k)
        u_str = (
            f"${u['psnr_db']['mean']:.2f}\\pm{u['psnr_db']['half_ci']:.2f}$ | "
            f"${u['ssim']['mean']:.3f}\\pm{u['ssim']['half_ci']:.3f}$ | "
            f"${u['lpips_alex']['mean']:.3f}\\pm{u['lpips_alex']['half_ci']:.3f}$ | "
            f"${u['grad_corr']['mean']:.3f}\\pm{u['grad_corr']['half_ci']:.3f}$ | "
            f"${u['uiqm']['mean']:.2f}\\pm{u['uiqm']['half_ci']:.2f}$"
        )
        if not e:
            e_str = "— | — | — | — | —"
        else:
            e_str = (
                f"${e['psnr_db']['mean']:.2f}\\pm{e['psnr_db']['half_ci']:.2f}$ | "
                f"${e['ssim']['mean']:.3f}\\pm{e['ssim']['half_ci']:.3f}$ | "
                f"${e['lpips_alex']['mean']:.3f}\\pm{e['lpips_alex']['half_ci']:.3f}$ | "
                f"${e['grad_corr']['mean']:.3f}\\pm{e['grad_corr']['half_ci']:.3f}$ | "
                f"${e['uiqm']['mean']:.2f}\\pm{e['uiqm']['half_ci']:.2f}$"
            )
        print(f"| {disp} | {p} | {g} | {u_str} | {e_str} |")

    print("\n=== TABLE VII ROWS (point ± 95% bootstrap half-CI) ===")
    rows = [
        ("matched_192x256", "Raw", "raw_identity", "`Raw -> Raw`", "`192×256`", "Baseline"),
        ("matched_192x256", "Raw", "contrast_stretch", "`Raw -> contrast_stretch`", "`192×256`", "Zero-shot"),
        ("matched_192x256", "Raw", "gray_world", "`Raw -> gray_world`", "`192×256`", "Zero-shot"),
        ("matched_192x256", "Raw", "UShapeTransformer", "`Raw -> UShapeTransformer`", "`192×256`", "Zero-shot"),
        ("matched_192x256", "Raw", "WaterNet", "`Raw -> WaterNet`", "`192×256`", "Zero-shot"),
        ("matched_192x256", "Raw", "FUnIEGAN", "`Raw -> FUnIEGAN`", "`192×256`", "Zero-shot"),
        ("matched_192x256", "Raw", "clahe_lab", "`Raw -> clahe_lab`", "`192×256`", "Zero-shot"),
        ("matched_192x256", "Raw", "V1_Scalar", "`Raw -> V1_Scalar` (UIEB)", "`192×256`", "Zero-shot"),
        ("matched_192x256", "Raw", "V2_SpecPhys", "`Raw -> V2_SpecPhys` (UIEB)", "`192×256`", "Zero-shot"),
        ("matched_192x256", "Raw", "V2_SpecWavelet", "`Raw -> V2_SpecWavelet` (UIEB)", "`192×256`", "Zero-shot"),
        ("matched_192x256", "Raw", "V2_Full_TaskGated", "**`Raw -> V2_Full_TaskGated`**", "`192×256`", "**Zero-shot (Ours)**"),
        ("matched_192x256", "ContrastStretch", "contrast_stretch", "`CS -> CS`", "`192×256`", "Adapted"),
        ("matched_192x256", "WaterNet", "WaterNet", "`WaterNet -> WaterNet`", "`192×256`", "Adapted"),
        ("matched_192x256", "FUnIEGAN", "FUnIEGAN", "`FUnIEGAN -> FUnIEGAN`", "`192×256`", "Adapted"),
        ("matched_192x256", "PIv2_Full", "V2_Full_TaskGated", "**`PIv2_Full -> PIv2_Full`**", "`192×256`", "**Adapted (Ours)**"),
        ("native", "Raw", "raw_identity", "`Raw -> Raw`", "`Native`", "Baseline"),
        ("native", "Raw", "contrast_stretch", "`Raw -> contrast_stretch`", "`Native`", "Zero-shot"),
        ("native", "Raw", "WaterNet", "`Raw -> WaterNet`", "`Native`", "Zero-shot"),
        ("native", "Raw", "FUnIEGAN", "`Raw -> FUnIEGAN`", "`Native`", "Zero-shot"),
        ("native", "Raw", "UShapeTransformer", "`Raw -> UShapeTransformer`", "`Native`", "Zero-shot"),
        ("native", "ContrastStretch", "contrast_stretch", "`CS -> CS`", "`Native`", "Adapted"),
        ("native", "WaterNet", "WaterNet", "`WaterNet -> WaterNet`", "`Native`", "Adapted"),
        ("native", "FUnIEGAN", "FUnIEGAN", "`FUnIEGAN -> FUnIEGAN`", "`Native`", "Adapted"),
    ]
    for r, tr, te, disp, res_s, mode in rows:
        dl = t7[f"deeplab__{r}__{tr}_to_{te}"]
        sf = t7[f"segformer__{r}__{tr}_to_{te}"]
        print(
            f"| {disp} | {res_s} | {mode} | "
            f"${dl['macro_miou']['point']:.3f}\\pm{dl['macro_miou']['half_ci']:.3f}$ | "
            f"${dl['boundary_miou']['point']:.3f}\\pm{dl['boundary_miou']['half_ci']:.3f}$ | "
            f"${dl['ro_bnd']['point']:.3f}\\pm{dl['ro_bnd']['half_ci']:.3f}$ | "
            f"${dl['pix_acc']['point']:.3f}\\pm{dl['pix_acc']['half_ci']:.3f}$ | "
            f"${sf['macro_miou']['point']:.3f}\\pm{sf['macro_miou']['half_ci']:.3f}$ | "
            f"${sf['boundary_miou']['point']:.3f}\\pm{sf['boundary_miou']['half_ci']:.3f}$ | "
            f"${sf['ro_bnd']['point']:.3f}\\pm{sf['ro_bnd']['half_ci']:.3f}$ | "
            f"${sf['pix_acc']['point']:.3f}\\pm{sf['pix_acc']['half_ci']:.3f}$ |"
        )


if __name__ == "__main__":
    main()

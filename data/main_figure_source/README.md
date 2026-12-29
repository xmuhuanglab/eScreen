# Main Figure source data (Figure 3–5)

Generated 2026-12-29 from the final analysis notebooks `Analysis/Figure3.ipynb`, `Analysis/Figure4.ipynb` and `Analysis/Figure5.ipynb` and the input files under `data/fig3/`, `data/fig4/`, `data/fig5/`.

Each workbook contains one sheet per plotted data table, plus a `README` sheet (reading notes) and a `Sheet_Index` sheet (one-line description of every sheet). Values are recomputed from the packaged inputs with the notebook expressions; no subsampling was applied. The workbook sheets are long-format or wide-format tables exactly as needed to recreate the plotted data. Projections such as display offsets, capped bar heights, normalized lollipop heights, colors, brackets and label coordinates are stored next to the underlying values where they are part of the plotted data. Fonts, figure sizes and decorative annotations are not stored.

## Output files

| File | Content |
|---|---|
| `Source_Data_Fig3.xlsx` | Figure 3 source data, 27 data sheets + README + Sheet_Index |
| `Source_Data_Fig4.xlsx` | Figure 4 source data, 18 data sheets + README + Sheet_Index |
| `Source_Data_Fig5.xlsx` | Figure 5 source data, 27 data sheets + README + Sheet_Index |
| `builders/build_fig3_source_data.py`, `builders/build_fig4_source_data.py`, `builders/build_fig5_source_data.py` | Builder scripts that regenerate the three workbooks from the inputs below |

## Figure 3 — `Source_Data_Fig3.xlsx`

Input directory: `data/fig3/` (plus `data/fig3/locus/` for 3b). Notebook: `Analysis/Figure3.ipynb`.

| Panel | Workbook sheets | Original input data | Notes |
|---|---|---|---|
| 3a | `Fig3a_finetune`, `Fig3a_insilico`, `Fig3a_combined` | None external — AUROC/AUPRC values, cell-line sample sizes and positive rates are hard-coded in `Figure3.ipynb` cells 4–6 | 7 fine-tuned methods × 5 cell lines; 4 in-silico methods × 5 cell lines; combined mean ± s.d. (ddof=1) summary |
| 3b | `Fig3b_CRE`, `Fig3b_chip`, `Fig3b_genes`, `Fig3b_metrics` | `data/fig3/locus/NRF1_chr17_1595744_1695744_{cre_scores,cre_scores_raw,chip_profile,genes}.tsv`, `data/fig3/locus/MXI1_chr2_197400613_197600613_{...}.tsv`, and `data/fig3/locus/raw/*_cre_scores_raw.tsv` | Leakage-filtered CRE bars, ChIP profiles, gene models and footer metrics recomputed from the plotted CREs |
| 3c | `Fig3c_func_peak`, `Fig3c_access_peak`, `Fig3c_eqtl` | `data/fig3/func_peak_signals.npz`, `data/fig3/access_peak_signals.npz`, `data/fig3/eqtl_enrichment_results.pkl` | Peak profiles around functional/accessibility-defined peaks; eQTL enrichment bars (iPSC divided by 20 for display) |
| 3d | `Fig3d_tracks`, `Fig3d_predictions`, `Fig3d_control_points`, `Fig3d_genes` | `data/fig3/track_data_CEP43.npz`, `data/fig3/cep43_predictions.tsv`, `data/fig3/cep43_genes.tsv` | CEP43 locus chr6:166.98–167.02 Mb; ETS1/ATAC tracks, raw and PCHIP-logistic predictions, control points, gene models |
| 3g | `Fig3g_rank_K562`, `Fig3g_GO_K562`, `Fig3g_rank_A549`, `Fig3g_GO_A549` | `data/fig3/rank_K562_dual.tsv`, `data/fig3/pathway_K562_dualKO.txt`, `data/fig3/rank_A549_dual.tsv`, `data/fig3/pathway_A549_dualKO.txt` | dual-SpCas9 tRRA rank (rows with tRRA available, sorted descending) and dual-KO GO terms |
| 3h | `Fig3h_loci`, `Fig3h_targets`, `Fig3h_ENCODE`, `Fig3h_tracks` | `data/fig3/se_locus_3h.pkl.gz` | Five super-enhancer loci; metadata, target CREs, ENCODE bars, six K562 tracks (downsampled every 10 bp as stored) |
| 3i | `Fig3i_CRISPRi`, `Fig3i_dualSpCas9`, `Fig3i_brackets` | `data/fig3/CRISPRi_K562.annotated.txt`, `data/fig3/dualKO_K562.annotated.txt` | LFC per CRE for Negative, Essential, Reported, High(0.5), Low(0.5); brackets are hard-coded |
| 3j | `Fig3j_venn` | Hard-coded in `Figure3.ipynb` (CRISPRi hits 115, dual-SpCas9 hits 153, overlap 47) | No raw file used for this panel |
| 3k | `Fig3k_topk` | Hard-coded in `Figure3.ipynb` cell 28 (precision of shared CRISPR hits at K=10..50, baseline 0.089) | No raw file used for this panel |

Panels 3e and 3f have no cells in `Analysis/Figure3.ipynb` and are not included.

## Figure 4 — `Source_Data_Fig4.xlsx`

Input directory: `data/fig4/`. Notebook: `Analysis/Figure4.ipynb`.

| Panel | Workbook sheets | Original input data | Notes |
|---|---|---|---|
| 4b | `Fig4b_metadata`, `Fig4b_logos` | `data/fig4/fig4b_preprocessed.pkl` | Three cross-context CRE logos (GATA1, SOX2, CEBPA): JASPAR reference PWM and K562/hPSC/HepG2 contribution logo heights per position/base |
| 4c | `Fig4c_heatmap_matrix`, `Fig4c_heatmap_rows`, `Fig4c_heatmap_columns`, `Fig4c_boxplot_values`, `Fig4c_boxplot_stats` | `data/fig4/heatmap_boxplot_points_norm_mean_tf_cre_all_lineages_matrix_zscore.csv`; `data/fig4/fig2_{tf}_norm_mean_three_way_hits_wide.csv` for the 12 TFs | 36-row × 1413-column heatmap matrix and long row/column metadata; per-TF boxplot point values and summary statistics |
| 4d | `Fig4d_tf_pairs`, `Fig4d_stats` | `data/fig4/tf_mean_median_all_pairs.csv` | Three lineage comparisons (K562–HepG2, K562–hPSC, hPSC–HepG2), mean delta gradient vs median delta log2 ChIP; reverse-coded comparisons sign-flipped as in the notebook |
| 4f | `Fig4f_BE_rank`, `Fig4f_BE_GO` | `data/fig4/BER1.gene_summary.txt`; first 10 rows of `data/fig4/BETF_select.txt` | Base-editing ranked plot and Gene Ontology bars (bar length −log10(P-value)) |
| 4g | `Fig4g_locus_metadata`, `Fig4g_SNP`, `Fig4g_CRE`, `Fig4g_DNase`, `Fig4g_genes`, `Fig4g_logo_metadata`, `Fig4g_logo_values` | `data/fig4/fig4g_locus19.pkl.gz`, `data/fig4/fig4g_locus9.pkl.gz`, `data/fig4/weight_AMLmut4300.npz`, `data/fig4/weight_AMLmut9779.npz` | Updated 2026-12-29 rerun pickles for rs2079604/SNAI2 (highlighted AMLmut4300) and rs77630707/TCF7 (highlighted AMLmut9779); per-base DNase and WT/mutant logo values |

The notebook defines numeric panels 4b, 4c, 4d, 4f and 4g only; panels 4a/4e (if any) are not present in `Analysis/Figure4.ipynb`.

## Figure 5 — `Source_Data_Fig5.xlsx`

Input directory: `data/fig5/`. Notebook: `Analysis/Figure5.ipynb`.

| Panel | Workbook sheets | Original input data | Notes |
|---|---|---|---|
| 5b | `Fig5b_SE_violin`, `Fig5b_TFRC_violin`, `Fig5b_brackets`, `Fig5b_group_sizes` | `data/fig5/se_validation_violin.npz`; `data/fig5/tfrc_facs_sgrna.txt`, `data/fig5/tfrc_prolif_sgrna.txt`, `data/fig5/tfrc_cre_function_score.txt` | SE validation violins (nf/f/cf arrays); TFRC validation sgRNA-level normalized LFC. FACS uses `clip(LFC,0,999)/max(LFC)`; proliferation uses `clip(-LFC,0,999)/max(-LFC)`. A Core&Functional gene appears in both Functional (group_A) and Core&Functional (group_B) exactly as in the notebook plot |
| 5c | `Fig5c_necessity_sufficiency`, `Fig5c_tracks`, `Fig5c_metadata` | `data/fig5/ephA2_preprocessed.pkl`; `data/fig5/epi_DNase_chr1_16153000_16183000.npy`, `data/fig5/epi_H3K27ac_chr1_16153000_16183000.npy`, `data/fig5/epi_EP300_chr1_16153000_16183000.npy` | EPHA2/1p36 chromosome 1:16,153,000–16,183,000 locus: necessity/sufficiency scores per CRE and raw DNase/H3K27ac/EP300 tracks with plotted fill tops raw/max − 1.0/−1.5/−2.0. `prep['Epah2table']` is loaded by the notebook but not plotted, so it is not included |
| 5e | `Fig5e_NAR_points`, `Fig5e_NAR_stats`, `Fig5e_Gasperini_points`, `Fig5e_Gasperini_stats` | `data/fig5/lilei_interaction_list.txt`, `data/fig5/lilei_results.pkl`; `data/fig5/gasperini_2019_high_low.npz` | NAR: 37,841 enhancer–gene interactions; ipscore = Σ(result[0]−result[1]); High = ipscore above its 75th percentile; plotted value −log10(Pvalue); Background = all rows including High. Gasperini: exp(beta) for High (n=101) vs Low (n=860), two-sided Mann–Whitney U |
| 5f | `Fig5f_tracks`, `Fig5f_interaction_matrix`, `Fig5f_connections`, `Fig5f_gene_model`, `Fig5f_layout` | `data/fig5/interaction_chr1.pkl`, `data/fig5/fig5f_tracks.npz` | SMYD3 hub chr1:246,136,000–246,196,000: 3000-bin normalized tracks (H3K4me3, H3K27ac, DNase, GATA1, CTCF), 100×30 binary interaction heatmap, five loop arcs, gene body/exons; hub column 8 (16–18 kb) and non-hub column 18 (36–38 kb) highlighted in the plot |
| 5g | `Fig5g_ENCODE_CREs`, `Fig5g_prediction_bins`, `Fig5g_reftop_lollipops`, `Fig5g_tracks`, `Fig5g_transcripts`, `Fig5g_exons`, `Fig5g_enhancer_labels`, `Fig5g_metadata` | `data/fig5/tfrc_TFRCLIST.pkl`, `data/fig5/tfrc_o_flat.npy`, `data/fig5/tfrc_epi_160k.npz`, `data/fig5/tfrc_genes.pkl`, `data/fig5/tfrc_Eloci.tsv` | TFRC local landscape chr3:196,054,000–196,213,999: 800 prediction bins, 160,000-bp raw/plotted tracks, 154 ENCODE CRE bars, 30 transcripts/exons, in-window enhancer labels (RNG seed 0), and top-10 CREs ranked by raw prediction at each CRE's single 200-bp start bin (`(start−WS)//200`, stable descending). Lollipop x positions nudged by MIN_GAP=2.2 kb; necessity/sufficiency min–max normalized within top-10 for display |
| 5i | `Fig5i_FACS_rank`, `Fig5i_Proliferation_rank`, `Fig5i_metadata` | `data/fig5/tfrc_facs_gene.txt`, `data/fig5/tfrc_prolif_gene.txt` | TFRC FACS rank uses −log10(`pos|score`) and proliferation rank uses −log10(`neg|score`) as coded in the notebook; threshold 1.3; gene labels per notebook cells 16–17 |

The notebook defines numeric panels 5b, 5c, 5e, 5f, 5g and 5i only.

## Value boundaries

- "Original input data" means the packaged files under `data/fig3–5/` that the final notebooks actually read. Several of these files are already processed matrices or dictionaries (`.pkl`, `.npz`, `.csv`, `.tsv`), not sequencing reads or raw screen tables; this workbook does not re-run upstream processing before those files.
- Hard-coded values (3a, 3j, 3k, parts of 3i brackets and 5 labels/offsets) have no separate source file in the repository; their provenance is the cited notebook cell.
- Workbook structure was checked by reopening all three files: sheet dimensions, row widths, finite numeric values and absence of CJK text all pass. The key Figure 5 statistics were spot-checked against the notebook expressions (e.g. NAR high vs background p = 5.258e-28, Gasperini p = 0.002142, top-10 TFRC CREs selected from raw start-bin predictions).

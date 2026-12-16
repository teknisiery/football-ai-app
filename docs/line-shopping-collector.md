# Koleksi line shopping Sbobet/Crown — rancangan 2026-12-16

Tujuan: mengukur gain harga terbaik vs Bet365 dan CLV harga
terbaik secara prospektif. Shadow pencatatan saja: kosong/gagal
TIDAK menolak upload, TIDAK mengubah gate komplit, keputusan,
threshold, atau stake Paper Rp0.

## Yang dikumpulkan kolektor odds (jendela upload 1–3 jam pra-KO)

Di snapshot odds yang sama dengan Bet365 (goaloo t=1 mixodds),
ambil baris Sbobet dan Crown untuk OU dan AH, lalu tulis kolom
pada CSV odds/baris match:

- `ls_source` = `goaloo`
- `ls_odds_snapshot_at_utc` = timestamp UTC ISO berzona saat
  harga dibaca (bukan waktu file UTC+8 mentah)
- `ls_sbobet_ou_line`, `ls_sbobet_over_odds`,
  `ls_sbobet_under_odds`, `ls_sbobet_ah_line`,
  `ls_sbobet_ah_home_odds`, `ls_sbobet_ah_away_odds`
- `ls_crown_ou_line`, `ls_crown_over_odds`,
  `ls_crown_under_odds`, `ls_crown_ah_line`,
  `ls_crown_ah_home_odds`, `ls_crown_ah_away_odds`

Aturan:
- Cocokkan nama tim + garis; harga terbaik hanya dibandingkan
  pada garis OU sama dengan Bet365.
- Format odds desimal; odds HK dikonversi sebelum ditulis.
- Bandar tidak menawarkan pasar/garis: kosongkan kolomnya,
  jangan salin harga Bet365 (itu yang membuat coverage lama 0).
- Snapshot sesudah kickoff ditandai after_kickoff oleh aplikasi
  dan dikeluarkan dari metrik.
- Closing line shopping (harga terbaik 1–30 menit pra-KO) tahap
  berikutnya sesudah coverage snapshot terbukti; jangan campur
  dengan closing Bet365 yang sudah ada.

## Instruksi cron upload (tambahan, tanpa mengubah gate)

"Pada pass odds goaloo, selain Bet365 1X2/AH/OU dan CS Sbobet,
catat juga OU/AH Sbobet dan Crown ke kolom ls_* beserta
ls_source=goaloo dan ls_odds_snapshot_at_utc. Kegagalan bandar
kedua dilaporkan sebagai kendala line shopping, match tetap
di-upload bila gate komplit Bet365/stats/mentalitas/BeSoccer
lolos. Jangan menahan match menunggu harga bandar kedua."

## Evaluasi

Evaluator Learning: coverage complete/incomplete, gain Over/
Under rata-rata vs Bet365, target 1.300 complete snapshot.
Promosi hanya bila gain konsisten positif dan CLV harga terbaik
positif; bukan alasan membuka taruhan nyata sendiri.

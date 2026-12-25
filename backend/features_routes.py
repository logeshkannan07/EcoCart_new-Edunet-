from pathlib import Path
from flask import Blueprint, jsonify, request, Response
import pandas as pd

from auth import login_required, get_session_user
from database import get_db_connection

features_bp = Blueprint("features", __name__)

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "products.csv"


def _load_products_df() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH)
    df["total_kg_co2e"] = (
        df["manufacturing_emissions_kg"].astype(float)
        + df["transport_emissions_kg"].astype(float)
    ).round(3)
    return df


@features_bp.route("/api/products", methods=["GET"])
def list_products():
    """Return all products from products.csv for comparison and alternative selectors."""
    try:
        df = _load_products_df()
        items = df[
            [
                "product_id",
                "product_name",
                "category",
                "material",
                "weight_kg",
                "manufacturing_emissions_kg",
                "transport_emissions_kg",
                "total_kg_co2e",
            ]
        ].to_dict(orient="records")
        return jsonify({"products": items})
    except Exception as exc:
        return jsonify({"error": f"Unable to load products: {exc}"}), 500


@features_bp.route("/api/products/compare", methods=["POST"])
def compare_products():
    """Compare two or more products from products.csv."""
    data = request.get_json(silent=True) or {}
    product_ids = data.get("product_ids", [])

    if not isinstance(product_ids, list) or len(product_ids) < 2:
        return jsonify({"error": "Please select at least 2 products to compare."}), 400

    cleaned_ids = [str(pid).strip().upper() for pid in product_ids if str(pid).strip()]
    if len(set(cleaned_ids)) < 2:
        return jsonify({"error": "Please select at least 2 distinct products to compare."}), 400

    try:
        df = _load_products_df()
    except Exception as exc:
        return jsonify({"error": f"Unable to load dataset: {exc}"}), 500

    matched = df[df["product_id"].isin(cleaned_ids)]
    if len(matched) < 2:
        return jsonify({"error": "One or more selected products were not found in the dataset."}), 404

    products = matched[
        [
            "product_id",
            "product_name",
            "category",
            "material",
            "weight_kg",
            "manufacturing_emissions_kg",
            "transport_emissions_kg",
            "total_kg_co2e",
        ]
    ].to_dict(orient="records")

    lowest = min(products, key=lambda x: x["total_kg_co2e"])
    highest = max(products, key=lambda x: x["total_kg_co2e"])
    diff = round(highest["total_kg_co2e"] - lowest["total_kg_co2e"], 3)

    summary = (
        f"{lowest['product_name']} ({lowest['product_id']}) has the lowest carbon footprint at "
        f"{lowest['total_kg_co2e']} kg CO2e, saving {diff} kg CO2e compared to "
        f"{highest['product_name']} ({highest['total_kg_co2e']} kg CO2e)."
    )

    return jsonify(
        {
            "products": products,
            "lowest_product_id": lowest["product_id"],
            "summary": summary,
        }
    )


SUBSTITUTE_GROUPS = {
    "P002": "water_container",
    "P015": "water_container",
    "P052": "water_container",
    "P007": "notebook_paper",
    "P018": "notebook_paper",
    "P011": "personal_audio",
    "P027": "personal_audio",
    "P021": "towels",
    "P037": "towels",
    "P082": "towels",
    "P001": "everyday_topwear",
    "P023": "everyday_topwear",
    "P051": "everyday_topwear",
    "P025": "bottomwear",
    "P044": "bottomwear",
    "P071": "bottomwear",
    "P010": "coffee_mug",
    "P060": "coffee_mug",
    "P012": "bedsheet",
    "P062": "bedsheet",
    "P013": "laptop_stand",
    "P063": "laptop_stand",
    "P014": "wallet",
    "P064": "wallet",
    "P019": "lunchbox",
    "P067": "lunchbox",
    "P041": "carabiner",
    "P086": "carabiner",
    "P042": "belt",
    "P087": "belt",
    "P047": "camp_chair",
    "P091": "camp_chair",
    "P050": "laptop_sleeve",
    "P094": "laptop_sleeve",
}


def _get_substitute_group(product_id: str) -> str:
    pid = product_id.strip().upper()
    return SUBSTITUTE_GROUPS.get(pid, f"unique_{pid}")


@features_bp.route("/api/products/<string:product_id>/alternatives", methods=["GET"])
def get_eco_alternatives(product_id: str):
    """Recommend lower-carbon alternatives from products.csv within the same substitute group."""
    pid = product_id.strip().upper()
    try:
        df = _load_products_df()
    except Exception as exc:
        return jsonify({"error": f"Unable to load dataset: {exc}"}), 500

    target_rows = df[df["product_id"] == pid]
    if target_rows.empty:
        return jsonify({"error": f"Product '{pid}' not found in dataset."}), 404

    target = target_rows.iloc[0]
    target_total = float(target["total_kg_co2e"])
    target_group = _get_substitute_group(pid)

    df["substitute_group"] = df["product_id"].astype(str).apply(_get_substitute_group)
    pool = df[
        (df["product_id"] != pid)
        & (df["substitute_group"] == target_group)
        & (df["total_kg_co2e"] < target_total)
    ].copy()

    pool = pool.sort_values(by="total_kg_co2e", ascending=True).head(5)

    alternatives = []
    for _, row in pool.iterrows():
        alt_total = float(row["total_kg_co2e"])
        reduction = round(target_total - alt_total, 3)
        pct = round((reduction / target_total) * 100.0, 1) if target_total > 0 else 0.0
        alternatives.append(
            {
                "product_id": str(row["product_id"]),
                "product_name": str(row["product_name"]),
                "category": str(row["category"]),
                "material": str(row["material"]),
                "total_kg_co2e": alt_total,
                "reduction_kg_co2e": reduction,
                "reduction_pct": pct,
            }
        )

    return jsonify(
        {
            "original": {
                "product_id": str(target["product_id"]),
                "product_name": str(target["product_name"]),
                "category": str(target["category"]),
                "material": str(target["material"]),
                "total_kg_co2e": target_total,
            },
            "alternatives": alternatives,
            "message": (
                "No lower-carbon alternatives found in this category."
                if not alternatives
                else f"Found {len(alternatives)} lower-carbon alternative(s)."
            ),
        }
    )


def _escape_pdf_text(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_styled_pdf(row, alternatives: list[dict]) -> bytes:
    """Generate a structured, styled EcoCart Sustainability Analysis PDF (PDF 1.4)."""
    cmds: list[str] = []

    def rect(x: float, y: float, w: float, h: float, fill_rgb=None, stroke_rgb=None):
        if fill_rgb:
            cmds.append(f"{fill_rgb[0]:.3f} {fill_rgb[1]:.3f} {fill_rgb[2]:.3f} rg")
        if stroke_rgb:
            cmds.append(f"{stroke_rgb[0]:.3f} {stroke_rgb[1]:.3f} {stroke_rgb[2]:.3f} RG")
        op = "B" if (fill_rgb and stroke_rgb) else ("f" if fill_rgb else "S")
        cmds.append(f"{x:.1f} {y:.1f} {w:.1f} {h:.1f} re {op}")

    def text(x: float, y: float, txt: str, size: int = 10, bold: bool = False, rgb=(0.11, 0.16, 0.13)):
        font = "/F2" if bold else "/F1"
        cmds.append(f"BT {font} {size} Tf {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg {x:.1f} {y:.1f} Td ({_escape_pdf_text(txt)}) Tj ET")

    # 1. Header Banner (Dark Forest Green #145233)
    rect(0, 722, 612, 70, fill_rgb=(0.078, 0.322, 0.200))
    text(40, 764, "ECOCART - SUSTAINABLE SHOPPING ANALYZER", size=14, bold=True, rgb=(1, 1, 1))
    text(40, 744, "Product Sustainability Analysis Report", size=11, bold=False, rgb=(0.90, 0.96, 0.93))
    text(40, 729, f"Report #{row['id']}  |  Generated: {row['created_at']}  |  User: {row['user_name']}", size=8, rgb=(0.82, 0.92, 0.87))

    # 2. Product Information Box
    text(40, 696, "1. Product Information", size=12, bold=True, rgb=(0.078, 0.322, 0.200))
    rect(40, 606, 532, 82, fill_rgb=(0.97, 0.99, 0.98), stroke_rgb=(0.85, 0.90, 0.87))
    text(52, 670, f"Product Name: {row['product_name']}", size=10, bold=True)
    text(52, 652, f"Category: {row['category'] or 'N/A'}", size=9)
    text(310, 652, f"Material: {row['material'] or 'N/A'}", size=9)
    wt_str = f"{row['weight_kg']} kg" if row["weight_kg"] is not None else "N/A"
    text(52, 634, f"Weight: {wt_str}", size=9)
    text(310, 634, f"Source: {row['source'] or 'EcoCart Analyzer'}", size=9)
    text(52, 616, f"Route: {row['manufacturing_location'] or 'N/A'} -> {row['delivery_location'] or 'N/A'} ({row['transport_distance_km'] or 0} km, {row['transport_mode'] or 'N/A'})", size=9)

    # 3. Carbon Footprint Summary Cards
    text(40, 582, "2. Carbon Footprint Summary", size=12, bold=True, rgb=(0.078, 0.322, 0.200))
    mfg = float(row["manufacturing_kg_co2e"])
    trans = float(row["transport_kg_co2e"])
    tot = float(row["total_kg_co2e"])

    rect(40, 518, 168, 56, fill_rgb=(0.96, 0.98, 0.97), stroke_rgb=(0.85, 0.90, 0.87))
    text(50, 554, "Manufacturing Emissions", size=9, rgb=(0.35, 0.43, 0.39))
    text(50, 532, f"{mfg:.3f} kg CO2e", size=13, bold=True)

    rect(222, 518, 168, 56, fill_rgb=(0.96, 0.98, 0.97), stroke_rgb=(0.85, 0.90, 0.87))
    text(232, 554, "Transportation Emissions", size=9, rgb=(0.35, 0.43, 0.39))
    text(232, 532, f"{trans:.3f} kg CO2e", size=13, bold=True)

    rect(404, 518, 168, 56, fill_rgb=(0.90, 0.96, 0.93), stroke_rgb=(0.078, 0.322, 0.200))
    text(414, 554, "Total Carbon Footprint", size=9, bold=True, rgb=(0.078, 0.322, 0.200))
    text(414, 532, f"{tot:.3f} kg CO2e", size=14, bold=True, rgb=(0.078, 0.322, 0.200))

    # 4. Emissions Breakdown Bar Chart
    text(40, 494, "3. Emissions Breakdown", size=12, bold=True, rgb=(0.078, 0.322, 0.200))
    denom = tot if tot > 0 else 1.0
    mfg_pct = (mfg / denom) * 100.0
    trans_pct = (trans / denom) * 100.0
    bar_w = 532.0
    mfg_w = max(2.0, bar_w * (mfg / denom))
    trans_w = max(0.0, bar_w - mfg_w)
    rect(40, 466, mfg_w, 16, fill_rgb=(0.220, 0.631, 0.412))
    if trans_w > 0:
        rect(40 + mfg_w, 466, trans_w, 16, fill_rgb=(0.169, 0.424, 0.690))
    text(40, 448, f"Manufacturing: {mfg_pct:.1f}% ({mfg:.3f} kg CO2e)   |   Transportation: {trans_pct:.1f}% ({trans:.3f} kg CO2e)", size=9)

    # 5. Sustainability Assessment
    text(40, 420, "4. Sustainability Assessment", size=12, bold=True, rgb=(0.078, 0.322, 0.200))
    dominant = "manufacturing material" if mfg >= trans else "transportation"
    text(40, 402, f"Primary emission driver: {dominant} ({max(mfg_pct, trans_pct):.1f}% of total {tot:.3f} kg CO2e).", size=9)

    # 6. Eco-Friendly Alternatives
    text(40, 372, "5. Eco-Friendly Alternatives", size=12, bold=True, rgb=(0.078, 0.322, 0.200))
    if not alternatives:
        text(40, 354, "No lower-carbon alternatives found in this category.", size=9, rgb=(0.35, 0.43, 0.39))
        y_cursor = 326
    else:
        y_cursor = 354
        for alt in alternatives[:3]:
            text(48, y_cursor, f"- {alt['product_id']} {alt['product_name']}: {alt['total_kg_co2e']:.3f} kg CO2e (saves {alt['reduction_kg_co2e']:.3f} kg / {alt['reduction_pct']}%)", size=9)
            y_cursor -= 16
        y_cursor -= 10

    # 7. Calculation Methodology & Disclaimer
    text(40, y_cursor, "6. Calculation Methodology & Disclaimer", size=12, bold=True, rgb=(0.078, 0.322, 0.200))
    text(40, y_cursor - 18, "Manufacturing = weight (kg) * material factor | Transport = (weight * distance * mode factor) / 1000", size=8)
    text(40, y_cursor - 34, "Disclaimer: Educational prototype estimates only; not scientifically verified Life Cycle Assessments (LCAs).", size=8, rgb=(0.35, 0.43, 0.39))

    # 8. Footer
    rect(0, 0, 612, 34, fill_rgb=(0.96, 0.98, 0.97))
    text(40, 12, "ECOCART - SUSTAINABLE SHOPPING ANALYZER", size=8, bold=True, rgb=(0.078, 0.322, 0.200))
    text(515, 12, "Page 1 of 1", size=8, rgb=(0.35, 0.43, 0.39))

    stream_data = "\n".join(cmds).encode("latin-1", errors="replace")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
        + stream_data
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        b"6 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(pdf)


@features_bp.route("/api/reports/analysis/<int:analysis_id>/pdf", methods=["GET"])
@login_required
def download_analysis_pdf(analysis_id: int):
    """Generate and download a PDF report for an analysis_history record owned by the user."""
    user = get_session_user()
    connection = get_db_connection()
    try:
        row = connection.execute(
            """
            SELECT a.*, u.name AS user_name, u.email AS user_email
            FROM analysis_history a
            INNER JOIN users u ON u.id = a.user_id
            WHERE a.id = ?
            """,
            (analysis_id,),
        ).fetchone()
    finally:
        connection.close()

    if row is None:
        return jsonify({"error": "Analysis record not found."}), 404

    if row["user_id"] != user["id"] and user["role"] != "admin":
        return jsonify({"error": "Unauthorized access to this analysis report."}), 403

    alternatives = []
    try:
        df = _load_products_df()
        matches = df[df["product_name"].astype(str).str.lower() == str(row["product_name"]).strip().lower()]
        if not matches.empty:
            pid = str(matches.iloc[0]["product_id"])
            target_total = float(matches.iloc[0]["total_kg_co2e"])
            target_group = _get_substitute_group(pid)
            df["substitute_group"] = df["product_id"].astype(str).apply(_get_substitute_group)
            pool = df[
                (df["product_id"] != pid)
                & (df["substitute_group"] == target_group)
                & (df["total_kg_co2e"] < target_total)
            ].sort_values(by="total_kg_co2e", ascending=True).head(3)
            for _, alt_row in pool.iterrows():
                alt_tot = float(alt_row["total_kg_co2e"])
                red = round(target_total - alt_tot, 3)
                pct = round((red / target_total) * 100.0, 1) if target_total > 0 else 0.0
                alternatives.append({
                    "product_id": str(alt_row["product_id"]),
                    "product_name": str(alt_row["product_name"]),
                    "total_kg_co2e": alt_tot,
                    "reduction_kg_co2e": red,
                    "reduction_pct": pct,
                })
    except Exception:
        alternatives = []

    pdf_bytes = _build_styled_pdf(row, alternatives)
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=ecocart_report_{analysis_id}.pdf"},
    )


@features_bp.route("/api/user/history", methods=["GET"])
@login_required
def get_user_history():
    """Return analysis history records belonging to the logged-in user."""
    user = get_session_user()
    connection = get_db_connection()
    try:
        rows = connection.execute(
            """
            SELECT id, product_name, category, total_kg_co2e, source, created_at
            FROM analysis_history
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 50
            """,
            (user["id"],),
        ).fetchall()
    finally:
        connection.close()

    history = [
        {
            "id": r["id"],
            "product_name": r["product_name"],
            "category": r["category"],
            "total_kg_co2e": r["total_kg_co2e"],
            "source": r["source"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
    return jsonify({"history": history})


@features_bp.route("/api/user/monthly-summary", methods=["GET"])
@login_required
def get_monthly_summary():
    """Return monthly carbon footprint analytics for the logged-in user."""
    user = get_session_user()
    connection = get_db_connection()
    try:
        rows = connection.execute(
            """
            SELECT
                strftime('%Y-%m', created_at) AS month,
                COUNT(*) AS analysis_count,
                ROUND(COALESCE(SUM(total_kg_co2e), 0), 3) AS total_kg_co2e,
                ROUND(COALESCE(AVG(total_kg_co2e), 0), 3) AS avg_kg_co2e
            FROM analysis_history
            WHERE user_id = ?
            GROUP BY strftime('%Y-%m', created_at)
            ORDER BY month DESC
            """,
            (user["id"],),
        ).fetchall()
    finally:
        connection.close()

    months = [
        {
            "month": r["month"],
            "analysis_count": r["analysis_count"],
            "total_kg_co2e": r["total_kg_co2e"],
            "avg_kg_co2e": r["avg_kg_co2e"],
        }
        for r in rows
    ]

    current_month = months[0] if len(months) >= 1 else None
    previous_month = months[1] if len(months) >= 2 else None

    trend = "No comparison data available"
    if current_month and previous_month:
        diff = round(current_month["total_kg_co2e"] - previous_month["total_kg_co2e"], 3)
        if diff > 0:
            trend = f"Increased by {diff} kg CO2e compared to {previous_month['month']}"
        elif diff < 0:
            trend = f"Decreased by {abs(diff)} kg CO2e compared to {previous_month['month']}"
        else:
            trend = f"Unchanged compared to {previous_month['month']}"

    return jsonify(
        {
            "months": months,
            "current_month": current_month,
            "previous_month": previous_month,
            "trend": trend,
        }
    )

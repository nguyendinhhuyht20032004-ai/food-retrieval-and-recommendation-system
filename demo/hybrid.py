import ast
import json
import os
from PIL import Image

import faiss
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

from sparce_retrieval import SparseSearchEngine

# ======================================================================= #
# ĐƯỜNG DẪN MÔI TRƯỜNG LOCAL
# ======================================================================= #
CSV_PATH        = "Cleaned_Food_Dataset_Multimodal.csv"
ENCODE_DIR      = "output_encode"
IMAGE_DIR       = "Food images"
TEXT_EMB_PATH   = os.path.join(ENCODE_DIR, "text_embeddings.npy")
IMG_EMB_PATH    = os.path.join(ENCODE_DIR, "image_embeddings.npy")
TEXT_IDX_PATH   = os.path.join(ENCODE_DIR, "text.index")
IMG_IDX_PATH    = os.path.join(ENCODE_DIR, "image.index")
GROUND_TRUTH    = "ground_truth.json"
TOP_K           = 10
ALPHA           = 0.6

# ======================================================================= #
# HÀM HỖ TRỢ HIỂN THỊ
# ======================================================================= #
def get_image_path(image_name):
    if pd.isna(image_name):
        return None
    img_name = str(image_name).strip()
    if not img_name.lower().endswith('.jpg'):
        img_name += '.jpg'
    path = os.path.join(IMAGE_DIR, img_name)
    if os.path.exists(path):
        return path
    return None

def format_ingredients(ing_str):
    try:
        ings = ast.literal_eval(ing_str)
        return "\n".join([f"- {item.capitalize()}" for item in ings])
    except:
        return ing_str

def render_sub_recommendations(dense_engine, doc_id, mode, parent_index):
    """Render 10 món tương tự dạng danh sách tên + điểm, không có ảnh."""
    sub_df = dense_engine.get_similar_items(doc_id=doc_id, top_k=10, mode=mode)
    sub_df = sub_df[~sub_df.index.isin(parent_index)]

    if sub_df.empty:
        st.info("Không tìm thấy món tương tự.")
        return

    for sub_rank, (_, sub_row) in enumerate(sub_df.iterrows(), 1):
        col_name, col_score = st.columns([4, 1])
        with col_name:
            st.markdown(f"**{sub_rank}.** {sub_row['Title']}")
        with col_score:
            st.markdown(f"`{sub_row['Similarity']:.3f}`")

# ======================================================================= #
# DENSE SEARCH ENGINE
# ======================================================================= #
class DenseSearchEngine:
    def __init__(self, text_emb_path, img_emb_path, text_idx_path, img_idx_path, df):
        self.df               = df
        self.text_embeddings  = np.load(text_emb_path).astype("float32")
        self.image_embeddings = np.load(img_emb_path).astype("float32")
        self.text_index       = faiss.read_index(text_idx_path)
        self.image_index      = faiss.read_index(img_idx_path)
        faiss.normalize_L2(self.text_embeddings)
        faiss.normalize_L2(self.image_embeddings)

    def get_scores_from_vec(self, query_vec: np.ndarray, target="combined") -> pd.Series:
        faiss.normalize_L2(query_vec)
        if target == "text":
            scores = (self.text_embeddings @ query_vec.T).squeeze()
        elif target == "image":
            scores = (self.image_embeddings @ query_vec.T).squeeze()
        else:
            scores_t = (self.text_embeddings @ query_vec.T).squeeze()
            scores_i = (self.image_embeddings @ query_vec.T).squeeze()
            scores = 0.5 * scores_t + 0.5 * scores_i
        return pd.Series(np.clip((scores + 1) / 2, 0, 1), index=self.df.index)

    def get_similar_items(self, doc_id: int, top_k: int = 10, mode: str = "text") -> pd.DataFrame:
        """Gợi ý dựa trên doc_id có sẵn trong dataset."""
        if mode == "text":
            anchor = self.text_embeddings[doc_id].reshape(1, -1)
            scores = (self.text_embeddings @ anchor.T).squeeze()
        elif mode == "image":
            anchor = self.image_embeddings[doc_id].reshape(1, -1)
            scores = (self.image_embeddings @ anchor.T).squeeze()
        else:  # combined
            anchor_t = self.text_embeddings[doc_id]
            anchor_i = self.image_embeddings[doc_id]
            scores = 0.5 * (self.text_embeddings @ anchor_t + self.image_embeddings @ anchor_i)

        score_series = pd.Series(scores, index=self.df.index).drop(index=doc_id, errors="ignore")
        top_ids = score_series.nlargest(top_k).index
        result = self.df.loc[top_ids, ["Title", "Ingredients", "Image_Name"]].copy()
        result["Similarity"] = score_series[top_ids].values
        return result

    def get_similar_from_vec(self, query_vec: np.ndarray, top_k: int = 10, mode: str = "image") -> pd.DataFrame:
        """Gợi ý tương tự từ một vector CLIP tùy ý (text hoặc ảnh upload)."""
        q = query_vec.copy().astype("float32").reshape(1, -1)
        faiss.normalize_L2(q)
        if mode == "text":
            scores = (self.text_embeddings @ q.T).squeeze()
        elif mode == "image":
            scores = (self.image_embeddings @ q.T).squeeze()
        else:
            scores_t = (self.text_embeddings @ q.T).squeeze()
            scores_i = (self.image_embeddings @ q.T).squeeze()
            scores = 0.5 * scores_t + 0.5 * scores_i
        score_series = pd.Series(np.clip((scores + 1) / 2, 0, 1), index=self.df.index)
        top_ids = score_series.nlargest(top_k).index
        result = self.df.loc[top_ids, ["Title", "Ingredients", "Image_Name"]].copy()
        result["Similarity"] = score_series[top_ids].values
        return result

# ======================================================================= #
# HYBRID SEARCH ENGINE
# ======================================================================= #
class HybridSearchEngine:
    def __init__(self, sparse_engine: SparseSearchEngine, dense_engine: DenseSearchEngine, df: pd.DataFrame, alpha: float = ALPHA):
        self.sparse  = sparse_engine
        self.dense   = dense_engine
        self.df      = df
        self.alpha   = alpha

    def search(self, query: str, query_clip_vec: np.ndarray = None, top_k: int = TOP_K) -> pd.DataFrame:
        if query.strip():
            bm25_scores = self.sparse.get_all_scores(query)
        else:
            bm25_scores = pd.Series(np.zeros(len(self.df)), index=self.df.index)

        if query_clip_vec is not None:
            clip_scores = self.dense.get_scores_from_vec(query_clip_vec, target="combined")
        else:
            clip_scores = pd.Series(np.zeros(len(self.df)), index=self.df.index)

        hybrid_scores = self.alpha * clip_scores + (1 - self.alpha) * bm25_scores
        top_ids = hybrid_scores.nlargest(top_k).index
        result  = self.df.loc[top_ids, ["Title", "Ingredients", "Image_Name"]].copy()
        result["BM25_Score"]   = bm25_scores[top_ids].round(4).values
        result["CLIP_Score"]   = clip_scores[top_ids].round(4).values
        result["Hybrid_Score"] = hybrid_scores[top_ids].round(4).values
        return result

# ======================================================================= #
# EVALUATION METRICS
# ======================================================================= #
def precision_at_k(retrieved_ids, relevant_ids, k):
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in relevant_ids)
    return hits / k if k > 0 else 0.0

def recall_at_k(retrieved_ids, relevant_ids, k):
    if not relevant_ids: return 0.0
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in relevant_ids)
    return hits / len(relevant_ids)

def reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids: return 1.0 / rank
    return 0.0

# ======================================================================= #
# LOAD ENGINES
# ======================================================================= #
@st.cache_resource(show_spinner="Đang khởi tạo hệ thống & Load CLIP Model...")
def load_engines():
    df            = pd.read_csv(CSV_PATH)
    sparse_engine = SparseSearchEngine(CSV_PATH)
    dense_engine  = DenseSearchEngine(TEXT_EMB_PATH, IMG_EMB_PATH, TEXT_IDX_PATH, IMG_IDX_PATH, df)
    hybrid_engine = HybridSearchEngine(sparse_engine, dense_engine, df)
    clip_model    = SentenceTransformer('clip-ViT-B-32')
    return df, sparse_engine, dense_engine, hybrid_engine, clip_model

# ======================================================================= #
# MAIN
# ======================================================================= #
def main():
    st.set_page_config(page_title="Food IR System", page_icon="🍽️", layout="wide")
    st.title("🍽️ Hệ thống Truy xuất Thông tin Công thức nấu ăn")
    st.caption("BM25 + CLIP Hybrid Search & Reranking | Nhóm 18")

    df, sparse_engine, dense_engine, hybrid_engine, clip_model = load_engines()

    st.sidebar.header("⚙️ Cài đặt Trọng số")
    alpha = st.sidebar.slider("Alpha (α) - Trọng số CLIP", 0.0, 1.0, ALPHA, 0.05)
    hybrid_engine.alpha = alpha
    top_k = st.sidebar.slider("Top K kết quả trả về", min_value=5, max_value=20, value=10, step=1)

    mode = st.sidebar.radio("Chức năng Hệ thống", [
        "🔍 Tìm kiếm Hybrid",
        "🎯 Gợi ý tương tự",
        "📊 Đánh giá hệ thống"
    ], index=0)

    # ================================================================== #
    # HYBRID SEARCH
    # ================================================================== #
    if mode == "🔍 Tìm kiếm Hybrid":
        st.header("🔍 Tìm kiếm Hybrid (BM25 & CLIP)")
        st.markdown("*Hỗ trợ **Text-to-Recipe** và **Lọc Boolean***")

        query = st.text_input("Nhập câu truy vấn", placeholder="Ví dụ: cold dessert for summer")

        with st.expander("🔧 Truy xuất Boolean (Lọc kết quả bằng Toán tử Logic)"):
            st.caption("Ví dụ: Tìm gà hoặc bò (OR), bắt buộc có tỏi (AND), và cấm hành tây (NOT)")
            c1, c2, c3 = st.columns(3)
            must_have_any = c1.text_input("Có ít nhất một (OR)", placeholder="Ví dụ: chicken, beef")
            must_have     = c2.text_input("Bắt buộc có (AND)", placeholder="Ví dụ: garlic")
            must_not_have = c3.text_input("Cấm chứa (NOT)", placeholder="Ví dụ: onion")

        search_btn = st.button("Tìm kiếm", type="primary")

        if search_btn and query.strip():
            with st.spinner("Đang tính toán Cosine Similarity và BM25 Score..."):
                text_vec  = clip_model.encode([query]).astype("float32").reshape(1, -1)
                must_list = [x.strip() for x in must_have.split(",")     if x.strip()] or None
                not_list  = [x.strip() for x in must_not_have.split(",") if x.strip()] or None
                any_list  = [x.strip() for x in must_have_any.split(",") if x.strip()] or None

                hybrid_results = hybrid_engine.search(query, query_clip_vec=text_vec, top_k=top_k)

                if must_list or not_list or any_list:
                    bool_ids = sparse_engine.boolean_filter(
                        must_have=must_list,
                        must_not_have=not_list,
                        should_have=any_list
                    )
                    hybrid_results = hybrid_results[hybrid_results.index.isin(bool_ids)]

            st.success(f"Tìm thấy **{len(hybrid_results)}** công thức phù hợp")

            for rank, (doc_id, row) in enumerate(hybrid_results.iterrows(), 1):
                with st.container(border=True):
                    col_img, col_info, col_score = st.columns([1.5, 3.5, 1])
                    with col_img:
                        img_path = get_image_path(row.get('Image_Name'))
                        if img_path:
                            st.image(img_path, use_container_width=True)
                        else:
                            st.info("🖼️ Không có ảnh")
                    with col_info:
                        st.markdown(f"### #{rank} — {row['Title']}")
                        with st.expander("🥗 Xem công thức / nguyên liệu"):
                            st.markdown(format_ingredients(row['Ingredients']))
                    with col_score:
                        st.metric("Điểm Reranking (Final)", f"{row['Hybrid_Score']:.3f}")
                        st.caption(f"BM25: {row['BM25_Score']:.3f}")
                        st.caption(f"CLIP: {row['CLIP_Score']:.3f}")

                    # ── Gợi ý lồng: chỉ tên + điểm ── #
                    with st.expander(f"🔁 các món tương tự với **{row['Title']}**"):
                        render_sub_recommendations(
                            dense_engine=dense_engine,
                            doc_id=doc_id,
                            mode="combined",
                            parent_index=hybrid_results.index
                        )

    # ================================================================== #
    # CONTENT-BASED RECOMMENDATION
    # ================================================================== #
    elif mode == "🎯 Gợi ý tương tự":
        st.header("🎯 Hệ thống Gợi ý dựa trên Nội dung")
        st.markdown("*Chọn chế độ để tìm kiếm bằng văn bản, hình ảnh, hoặc kết hợp cả hai*")

        rec_mode = st.radio(
            "Cơ sở gợi ý:",
            ["text", "image", "combined"],
            horizontal=True
        )

        query         = None
        uploaded_file = None

        if rec_mode == "text":
            query = st.text_input("Nhập mô tả món ăn", placeholder="Ví dụ: spicy noodle soup with beef")

        elif rec_mode == "image":
            col_up, col_prev = st.columns([3, 1])
            with col_up:
                uploaded_file = st.file_uploader("🖼️ Tải ảnh món ăn lên", type=["jpg", "jpeg", "png"])
            with col_prev:
                if uploaded_file is not None:
                    st.image(uploaded_file, caption="Ảnh truy vấn", use_container_width=True)

        else:  # combined
            col1, col2 = st.columns([3, 1])
            with col1:
                query         = st.text_input("Nhập mô tả món ăn", placeholder="Ví dụ: spicy noodle soup with beef")
                uploaded_file = st.file_uploader("🖼️ Tải ảnh món ăn lên", type=["jpg", "jpeg", "png"])
            with col2:
                if uploaded_file is not None:
                    st.image(uploaded_file, caption="Ảnh truy vấn", use_container_width=True)

        find_btn = st.button("Tìm Gợi ý", type="primary")

        if find_btn:
            if rec_mode == "text" and not (query and query.strip()):
                st.warning("⚠️ Vui lòng nhập mô tả món ăn.")
            elif rec_mode == "image" and uploaded_file is None:
                st.warning("⚠️ Vui lòng tải ảnh lên.")
            elif rec_mode == "combined" and not (query and query.strip()) and uploaded_file is None:
                st.warning("⚠️ Vui lòng nhập mô tả hoặc tải ảnh lên.")
            else:
                with st.spinner("Đang mã hóa và tính Cosine Similarity..."):
                    query_vec = None

                    if rec_mode == "text":
                        query_vec = clip_model.encode([query]).astype("float32").reshape(1, -1)
                    elif rec_mode == "image":
                        img = Image.open(uploaded_file).convert("RGB")
                        query_vec = clip_model.encode(img).astype("float32").reshape(1, -1)
                    else:  # combined
                        vecs = []
                        if query and query.strip():
                            vecs.append(clip_model.encode([query]).astype("float32").reshape(1, -1))
                        if uploaded_file is not None:
                            img = Image.open(uploaded_file).convert("RGB")
                            vecs.append(clip_model.encode(img).astype("float32").reshape(1, -1))
                        query_vec = np.mean(vecs, axis=0)

                    similar_df = dense_engine.get_similar_from_vec(
                        query_vec=query_vec,
                        top_k=top_k,
                        mode=rec_mode
                    )

                st.success(f"Tìm thấy **{len(similar_df)}** công thức tương tự")

                for rank, (sim_id, row) in enumerate(similar_df.iterrows(), 1):
                    with st.container(border=True):
                        c_img, c_info, c_score = st.columns([1.5, 3.5, 1])
                        with c_img:
                            img_path = get_image_path(row.get('Image_Name'))
                            if img_path:
                                st.image(img_path, use_container_width=True)
                            else:
                                st.info("🖼️ Không có ảnh")
                        with c_info:
                            st.markdown(f"**#{rank}. {row['Title']}**")
                            with st.expander("🥗 Nguyên liệu"):
                                st.markdown(format_ingredients(row['Ingredients']))
                        with c_score:
                            st.metric("Cosine Similarity", f"{row['Similarity']:.3f}")

                        # ── Gợi ý lồng: chỉ tên + điểm ── #
                        with st.expander(f"🔁 các món tương tự với **{row['Title']}**"):
                            render_sub_recommendations(
                                dense_engine=dense_engine,
                                doc_id=sim_id,
                                mode=rec_mode,
                                parent_index=similar_df.index
                            )

    # ================================================================== #
    # EVALUATION
    # ================================================================== #
    elif mode == "📊 Đánh giá hệ thống":
        st.header("📊 Đánh giá Độ chính xác Hệ thống")
        st.markdown("*Đo lường tự động trên tập Ground Truth*")

        if not os.path.exists(GROUND_TRUTH):
            st.error(f"❌ Không tìm thấy file `{GROUND_TRUTH}`. Vui lòng thêm tập Ground Truth vào thư mục!")
        else:
            if st.button("▶️ Chạy thuật toán đo lường", type="primary"):
                with st.spinner("Đang tính toán P@K, R@K và MRR..."):
                    try:
                        with open(GROUND_TRUTH, 'r', encoding='utf-8') as f:
                            ground_truth = json.load(f)

                        results_data = []
                        for q, rel_docs in ground_truth.items():
                            rel_set = set(str(x) for x in rel_docs)

                            bm25_top = sparse_engine.get_all_scores(q).nlargest(10).index.tolist()
                            bm25_res = [str(x) for x in bm25_top]
                            b_mrr = reciprocal_rank(bm25_res, rel_set)
                            b_p10 = precision_at_k(bm25_res, rel_set, 10)
                            b_r10 = recall_at_k(bm25_res, rel_set, 10)

                            q_vec = clip_model.encode([q]).astype("float32").reshape(1, -1)
                            hybrid_top = hybrid_engine.search(q, query_clip_vec=q_vec, top_k=10).index.tolist()
                            hybrid_res = [str(x) for x in hybrid_top]
                            h_mrr = reciprocal_rank(hybrid_res, rel_set)
                            h_p10 = precision_at_k(hybrid_res, rel_set, 10)
                            h_r10 = recall_at_k(hybrid_res, rel_set, 10)

                            results_data.append({
                                "Truy vấn (Query)": q,
                                "BM25_MRR": b_mrr, "Hybrid_MRR": h_mrr,
                                "BM25_P@10": b_p10, "Hybrid_P@10": h_p10,
                                "BM25_R@10": b_r10, "Hybrid_R@10": h_r10
                            })

                        df_details = pd.DataFrame(results_data)
                        df_summary = pd.DataFrame({
                            "Độ đo chuẩn (Metrics)": ["MRR", "Precision@10", "Recall@10"],
                            "BM25 Thuần túy": [
                                df_details["BM25_MRR"].mean(),
                                df_details["BM25_P@10"].mean(),
                                df_details["BM25_R@10"].mean()
                            ],
                            "Hybrid (BM25 + CLIP)": [
                                df_details["Hybrid_MRR"].mean(),
                                df_details["Hybrid_P@10"].mean(),
                                df_details["Hybrid_R@10"].mean()
                            ]
                        }).set_index("Độ đo chuẩn (Metrics)")

                        st.success(f"✅ Đã đo lường xong {len(ground_truth)} truy vấn Ground Truth!")

                        st.subheader("📈 1. Biểu đồ So sánh Tổng quan")
                        st.bar_chart(df_summary)
                        st.table(df_summary.style.format("{:.4f}"))

                        st.subheader("🔍 2. Phân tích Benchmark Chi tiết")
                        tab1, tab2 = st.tabs(["📊 Biểu đồ MRR", "🗄️ Bảng số liệu chi tiết"])
                        with tab1:
                            chart_mrr = df_details.set_index("Truy vấn (Query)")[["BM25_MRR", "Hybrid_MRR"]]
                            st.line_chart(chart_mrr)
                        with tab2:
                            st.dataframe(df_details, use_container_width=True)

                    except Exception as e:
                        st.error(f"Lỗi: {e}")

if __name__ == "__main__":
    main()
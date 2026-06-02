

import re
import string
import warnings

import numpy as np
from nltk.stem import WordNetLemmatizer
import pandas as pd
from rank_bm25 import BM25Okapi


class SparseSearchEngine:

    # ------------------------------------------------------------------ #
    # KHOI TAO                                                             #
    # ------------------------------------------------------------------ #

    def __init__(self, csv_path):
        """
        Doc du lieu CSV, xay dung BM25 index va Inverted Index.

        Tham so:
            csv_path (str): Duong dan toi file CSV chua du lieu cong thuc.
        """
        print("[SYSTEM] Dang khoi tao Sparse Search Engine (BM25 + Boolean)...")

        self.df = pd.read_csv(csv_path)

        self.df['IR_Ready_Title']       = self.df['IR_Ready_Title'].fillna("")
        self.df['IR_Ready_Ingredients'] = self.df['IR_Ready_Ingredients'].fillna("")

        self.corpus = (
            self.df['IR_Ready_Title'] + " " + self.df['IR_Ready_Ingredients']
        )

        # Tokenize: tach theo khoang trang, giu nguyen dau cau de BM25 hoat dong
        # (BM25 cu xu ly raw tokens, normalize chi dung trong inverted index)
        translator = str.maketrans('', '', string.punctuation)
        self.tokenized_corpus = [str(doc).lower().translate(translator).split() for doc in self.corpus]

        self.bm25 = BM25Okapi(self.tokenized_corpus)

        # [FIX LO HONG 3] Xay dung inverted index voi token da normalize
        self._build_inverted_index()

        self.lemmatizer = WordNetLemmatizer()
        print(f"[SYSTEM] Da lap chi muc xong {len(self.df)} cong thuc.\n")

    # ------------------------------------------------------------------ #
    # TIEN ICH: NORMALIZE TOKEN                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _normalize_token(token):
        """
        [FIX LO HONG 3] Cat dau cau o dau va cuoi token.

        Vi sao can:
            Corpus tieng Anh thuong viet: "chicken, beef, pork"
            Khi split() -> ["chicken,", "beef,", "pork"]
            -> Inverted index luu key "chicken," thay vi "chicken"
            -> Search "chicken" tra ve tap rong (false negative)

        Vi du:
            "peas,"    -> "peas"
            "chicken." -> "chicken"
            "salt&pepper" -> "salt&pepper"  (giu ky tu o GIUA tu, chi cat dau/cuoi)
        """
        return token.strip(string.punctuation)

    def _build_inverted_index(self):
        """
        Xay dung inverted index mot lan luc khoi tao.
        Moi token duoc normalize truoc khi luu de tranh false negative.

        Cau truc: tu_khoa_sach -> {doc_id_1, doc_id_2, ...}
        Do phuc tap xay dung: O(N x L).
        Tra cuu sau do: O(1).
        """
        self.inverted_index = {}

        for doc_id, tokens in zip(self.df.index, self.tokenized_corpus):
            for raw_token in tokens:
                # [FIX LO HONG 3] Normalize truoc khi luu vao index
                token = self._normalize_token(raw_token)
                if not token:
                    continue
                if token not in self.inverted_index:
                    self.inverted_index[token] = set()
                self.inverted_index[token].add(doc_id)

    # ------------------------------------------------------------------ #
    # XU LY QUERY                                                          #
    # ------------------------------------------------------------------ #

    def _clean_query(self, query):
        """Chuyen thuong, xoa dau cau, tach tu, lemmatize."""
        query = str(query).lower()
        query = query.translate(str.maketrans('', '', string.punctuation))
        tokens = query.split()
        # Lemmatize de dong bo voi corpus da xu ly
        # Vi du: "cookies" -> "cookie", "potatoes" -> "potato"
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def _lookup(self, word):
        """
        Tra cuu tap hop ID cong thuc chua dung tu khoa 'word'.

        [FIX LO HONG 1 - Word Boundary Trap]
        Phien ban cu: str.contains("pea") khop ca "peanut", "peach", "pear".
        Phien ban moi:
          - Tu don: dung inverted index -> chi khop dung token, khong khop
            chuoi con (vi "pea" va "peanut" la 2 key khac nhau trong index).
          - Cum tu: dung regex \\b<word>\\b thay vi str.contains thuan tuy.

        [FIX LO HONG 3] Normalize token truoc khi tra cuu inverted index.

        Tham so:
            word (str): Tu khoa can tra cuu (co the la cum tu).

        Ket qua tra ve:
            set: Tap hop doc_id chua dung tu/cum tu do.
        """
        word   = word.lower().strip()
        tokens = word.split()

        if len(tokens) == 1:
            # Tu don: inverted index da dam bao word boundary (key chinh xac)
            # "pea" se chi tim thay doc chua token "pea", KHONG tim thay "peanut"
            clean = self._normalize_token(tokens[0])
            return self.inverted_index.get(clean, set())

        # Cum tu (phrase search):
        # Buoc 1: lay giao de thu hep ung vien nhanh qua inverted index
        candidate_ids = None
        for token in tokens:
            clean     = self._normalize_token(token)
            token_ids = self.inverted_index.get(clean, set())
            candidate_ids = token_ids.copy() if candidate_ids is None \
                            else candidate_ids & token_ids

        if not candidate_ids:
            return set()

        # Buoc 2: xac nhan cum tu xuat hien LIEN TIEP bang regex word boundary
        # \bpeanut butter\b se KHONG khop "peanut buttered"
        # \bpea\b se KHONG khop "peanut" hay "peach"
        pattern  = r'\b' + re.escape(word) + r'\b'
        combined = (
            self.df.loc[list(candidate_ids), 'IR_Ready_Title'].str.cat(
                self.df.loc[list(candidate_ids), 'IR_Ready_Ingredients'],
                sep=" "
            )
        )
        mask = combined.str.contains(pattern, case=False, na=False, regex=True)
        return set(mask[mask].index)

    # ------------------------------------------------------------------ #
    # KIEM TRA VA CANH BAO NHAP NHANG AND vs OR                           #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _warn_if_ambiguous_or(must_have):
        """
        [FIX LO HONG 2] Phat hien va canh bao khi nguoi dung co the dang
        nham must_have (AND) voi phep OR.

        Heuristic: neu must_have chua >= 2 nguyen lieu co the THAY THE cho
        nhau (cac loai thit, cac loai sua...), rat co kha nang nguoi dung
        muon OR nhung viet nham AND.

        Vi du bi nham:
            must_have=["beef", "pork"]
            -> Thuc te: mon phai co CA thit bo VA thit lon cung luc (rat hiem)
            -> Co kha nang nguoi dung muon: co thit bo HOAC thit lon la du

        Giai phap dung: must_have_any=["beef", "pork"]
        """
        substitutable_groups = [
            {"beef", "pork", "chicken", "lamb", "turkey", "veal",
             "duck", "venison", "bison", "salmon", "tuna", "shrimp",
             "tofu", "tempeh"},
            {"milk", "almond milk", "oat milk", "soy milk", "coconut milk"},
            {"butter", "margarine", "oil", "olive oil", "coconut oil"},
        ]

        if len(must_have) < 2:
            return

        must_set = {w.lower() for w in must_have}

        for group in substitutable_groups:
            overlap = must_set & group
            if len(overlap) >= 2:
                words = ", ".join(f'"{w}"' for w in overlap)
                warnings.warn(
                    f"\n[CANH BAO - Nhap nhang AND/OR]\n"
                    f"  must_have={list(must_have)} la phep GIAO (AND).\n"
                    f"  -> Mon phai chua CA HAI {words} cung luc.\n"
                    f"  Neu muon 'co cai nay HOAC cai kia', su dung:\n"
                    f"    must_have_any={list(must_have)}\n",
                    stacklevel=3
                )
                return

    # ------------------------------------------------------------------ #
    # LOC BOOLEAN                                                          #
    # ------------------------------------------------------------------ #

    def boolean_filter(self, must_have=None, must_not_have=None,
                       should_have=None, must_have_any=None):
        """
        Loc tai lieu bang ly thuyet Tap hop (Set Theory).

        Tham so:
            must_have     (list[str]): AND  - Mon phai chua TAT CA cac tu nay.
            must_not_have (list[str]): NOT  - Mon khong duoc chua bat ky tu nao.
            should_have   (list[str]): OR   - Mon phai chua IT NHAT MOT tu.
            must_have_any (list[str]): OR   - Biet danh cua should_have,
                                             ten goi ro rang hon cho phep OR.

        Vi du de phân biet:
            # Mon phai co garlic VA onion (ca hai)
            must_have=["garlic", "onion"]

            # Mon co beef HOAC pork (mot trong hai la du)
            must_have_any=["beef", "pork"]

            # Mon khong duoc chua peanut hay tree nut
            must_not_have=["peanut", "almond", "cashew"]

        Ket qua tra ve:
            list[int]: Danh sach doc_id hop le.
        """
        must_have     = must_have     if must_have     is not None else []
        must_not_have = must_not_have if must_not_have is not None else []

        # must_have_any va should_have la hai ten goi cho cung mot phep OR
        or_list = []
        if should_have   is not None:
            or_list.extend(should_have)
        if must_have_any is not None:
            or_list.extend(must_have_any)

        # [FIX LO HONG 2] Kiem tra nhap nhang AND/OR truoc khi chay
        self._warn_if_ambiguous_or(must_have)

        valid_indices = set(self.df.index)

        # Phep GIAO (AND)
        for word in must_have:
            valid_indices &= self._lookup(word)
            if not valid_indices:
                return []

        # Phep HIEU (NOT)
        for word in must_not_have:
            valid_indices -= self._lookup(word)
            if not valid_indices:
                return []

        # Phep HOP (OR)
        if or_list:
            or_pool = set()
            for word in or_list:
                or_pool |= self._lookup(word)
            valid_indices &= or_pool

        return list(valid_indices)

    # ------------------------------------------------------------------ #
    # TIM KIEM CHINH                                                        #
    # ------------------------------------------------------------------ #

    def search(self, query="", must_have=None, must_not_have=None,
               should_have=None, must_have_any=None, top_k=5):
        """
        Tim kiem cong thuc ket hop Boolean Filter va BM25.

        Tham so:
            query         (str)      : Cau truy van tu nhien (BM25).
            must_have     (list[str]): AND  - Bat buoc phai chua tat ca.
            must_not_have (list[str]): NOT  - Tuyet doi khong chua.
            should_have   (list[str]): OR   - Chua it nhat mot (= must_have_any).
            must_have_any (list[str]): OR   - Biet danh cua should_have.
            top_k         (int)      : So ket qua tra ve toi da.

        Ket qua tra ve:
            pd.DataFrame: Cot Title, Ingredients, Score.
        """
        empty_result = pd.DataFrame(columns=['Title', 'Ingredients', 'Score'])

        # Neu khong co must_have tuong minh, tu dong ep AND toan bo tu trong query
        # Dam bao ket qua phai chua CA HAI "chocolate" va "cookies",
        # khong de BM25 cho diem cao chi vi co nhieu lan "chocolate"
        effective_must_have = must_have
        if query and must_have is None:
            stop = {"and", "or", "the", "a", "an", "with", "for",
                    "of", "in", "on", "to", "is", "at", "by"}
            # Lemmatize da xu ly o _clean_query, gio chi ep AND
            # nhung tu THUC SU CO trong corpus (inverted_index).
            # Tu nhu "high", "dinner", "good" khong co trong corpus
            # IR-ready -> bo qua, khong block ket qua.
            auto_must = [w for w in self._clean_query(query)
                         if w not in stop and len(w) > 2
                         and w in self.inverted_index]
            if auto_must:
                effective_must_have = auto_must

        valid_indices = self.boolean_filter(
            effective_must_have, must_not_have, should_have, must_have_any
        )

        if not valid_indices:
            print("[SEARCH] Khong co mon nao thoa man rang buoc Boolean.")
            return empty_result

        if query:
            all_scores = self.bm25.get_scores(self._clean_query(query))
        else:
            all_scores = np.ones(len(self.df))

        valid_indices_arr = np.array(valid_indices)
        valid_scores      = all_scores[valid_indices_arr]

        top_k_relative = np.argsort(valid_scores)[::-1][:top_k]
        top_k_real_ids = valid_indices_arr[top_k_relative]

        results          = self.df.loc[top_k_real_ids][['Title', 'Ingredients']].copy()
        results['Score'] = valid_scores[top_k_relative]

        if query:
            results = results[results['Score'] > 0]

        if results.empty:
            print("[SEARCH] Khong tim thay ket qua co lien quan den query.")

        return results

    # ------------------------------------------------------------------ #
    # HAM HO TRO THANH VIEN 3 (HYBRID RERANKING & EVALUATION)             #
    # ------------------------------------------------------------------ #

    def get_all_scores(self, query):
        """Tra ve diem BM25 chuan hoa [0,1] cho TOAN BO corpus."""
        raw_scores = self.bm25.get_scores(self._clean_query(query))
        score_series = pd.Series(raw_scores, index=self.df.index)

        min_s, max_s = score_series.min(), score_series.max()
        if max_s - min_s > 0:
            score_series = (score_series - min_s) / (max_s - min_s)
        else:
            score_series[:] = 0.0

        return score_series

    def get_scores_for_ids(self, query, doc_ids):
        """Tra ve diem BM25 cho mot tap doc_id cu the."""
        all_scores = self.get_all_scores(query)
        valid_ids = [i for i in doc_ids if i in all_scores.index]
        return all_scores.loc[valid_ids]

# ================================================================== #
# GIAO DIEN TRUY VAN TUONG TAC (INTERACTIVE QUERY INTERFACE)         #
# ================================================================== #

def _parse_list_input(raw):
    """Chuyen 'beef, pork' -> ['beef', 'pork']. Tra ve None neu bo trong."""
    if not raw.strip():
        return None
    return [w.strip() for w in raw.split(",") if w.strip()]


def _print_results(df):
    """In ket qua tim kiem ra console."""
    if df.empty:
        print("  -> Khong tim thay ket qua phu hop.\n")
        return
    print()
    for i, (_, row) in enumerate(df.iterrows(), 1):
        print(f"  {i}. [{row['Score']:.3f}] {row['Title']}")
        ingredients = str(row['Ingredients'])
        if len(ingredients) > 120:
            ingredients = ingredients[:120] + "..."
        print(f"     {ingredients}")
    print()


def run_query_interface(engine):
    """
    Giao dien dong lenh tuong tac de tim kiem cong thuc.

    Nguoi dung co the nhap:
        - query       : tu khoa tim kiem chinh (bat buoc)
        - must_have   : danh sach tu PHAI CO, ngan cach bang dau phay (AND)
        - must_not_have: danh sach tu KHONG DUOC CO (NOT)
        - must_have_any: danh sach tu CO IT NHAT MOT (OR)
        - top_k       : so ket qua tra ve (mac dinh 5)

    Nhap 'q' hoac de trong query de thoat.

    Vi du nhap:
        Query         : chocolate cookies
        Must have     : (Enter - bo qua)
        Must NOT have : peanut
        Must have any : (Enter - bo qua)
        Top K         : 5
    """
    print()
    print("=" * 60)
    print("  HE THONG TIM KIEM CONG THUC NAU AN (Sparse BM25)")
    print("  Nhap 'q' hoac Enter rong de thoat")
    print("=" * 60)

    while True:
        print("-" * 60)

        query = input("  Query         : ").strip()
        if not query or query.lower() == "q":
            print("  Thoat. Tam biet!")
            break

        raw_must     = input("  Must have     (AND, bo trong = khong dung): ").strip()
        raw_must_not = input("  Must NOT have (NOT, bo trong = khong dung): ").strip()
        raw_any      = input("  Must have any (OR,  bo trong = khong dung): ").strip()
        raw_topk     = input("  Top K         (Enter = mac dinh 5)        : ").strip()

        must_have     = _parse_list_input(raw_must)
        must_not_have = _parse_list_input(raw_must_not)
        must_have_any = _parse_list_input(raw_any)
        top_k         = int(raw_topk) if raw_topk.isdigit() else 5

        print()
        print(f"  Tim kiem : \"{query}\"")
        if must_have:
            print(f"  AND      : {must_have}")
        if must_not_have:
            print(f"  NOT      : {must_not_have}")
        if must_have_any:
            print(f"  OR       : {must_have_any}")
        print(f"  Top K    : {top_k}")

        results = engine.search(
            query=query,
            must_have=must_have,
            must_not_have=must_not_have,
            must_have_any=must_have_any,
            top_k=top_k,
        )
        _print_results(results)


if __name__ == "__main__":
    engine = SparseSearchEngine("Cleaned_Food_Dataset_Multimodal.csv")
    run_query_interface(engine)

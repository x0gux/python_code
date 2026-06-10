# -*- coding: utf-8 -*-
"""
혈당 위험도 영양 도메인 지식 모듈
=================================
음식명 → 영양 성분(탄수화물/당류/GI/GL) 매핑 테이블을 보관한다.
모델이 분류한 음식 라벨을 '혈당 위험도'라는 도메인 특화 문제로
연결하는 핵심 지식 베이스. (1단계 탐구 - 현장 적용 제안의 근거)
"""

import json

# ───────────────────────────────────────────────
# 혈당 위험도 영양 테이블 (Food-101 주요 음식 + 한식)
#   carb : 탄수화물(g)   sugar: 당류(g)
#   GI   : 혈당지수      GL   : 혈당부하지수
# ───────────────────────────────────────────────
NUTRITION_TABLE = {
    # 한식
    "bibimbap":            {"carb": 60, "sugar": 10, "GI": 60, "GL": 40},
    "kimchi":              {"carb": 5,  "sugar": 2,  "GI": 25, "GL": 2},
    "ramen":               {"carb": 60, "sugar": 5,  "GI": 65, "GL": 45},
    "fried_rice":          {"carb": 55, "sugar": 4,  "GI": 64, "GL": 38},
    # 서양식
    "pizza":               {"carb": 50, "sugar": 8,  "GI": 65, "GL": 35},
    "hamburger":           {"carb": 45, "sugar": 9,  "GI": 60, "GL": 30},
    "french_fries":        {"carb": 40, "sugar": 1,  "GI": 75, "GL": 35},
    "hot_dog":             {"carb": 25, "sugar": 5,  "GI": 58, "GL": 15},
    "donuts":              {"carb": 45, "sugar": 20, "GI": 76, "GL": 40},
    "waffles":             {"carb": 40, "sugar": 12, "GI": 76, "GL": 38},
    "pancakes":            {"carb": 38, "sugar": 8,  "GI": 67, "GL": 35},
    "ice_cream":           {"carb": 30, "sugar": 25, "GI": 61, "GL": 20},
    "chocolate_cake":      {"carb": 55, "sugar": 35, "GI": 70, "GL": 45},
    "cheesecake":          {"carb": 35, "sugar": 22, "GI": 56, "GL": 25},
    "macarons":            {"carb": 50, "sugar": 40, "GI": 72, "GL": 40},
    # 건강식
    "caesar_salad":        {"carb": 8,  "sugar": 2,  "GI": 25, "GL": 3},
    "greek_salad":         {"carb": 10, "sugar": 4,  "GI": 28, "GL": 4},
    "edamame":             {"carb": 10, "sugar": 2,  "GI": 18, "GL": 2},
    "miso_soup":           {"carb": 8,  "sugar": 1,  "GI": 35, "GL": 4},
    "sashimi":             {"carb": 2,  "sugar": 0,  "GI": 5,  "GL": 1},
    # 기타
    "spaghetti_carbonara": {"carb": 55, "sugar": 3,  "GI": 60, "GL": 38},
    "pad_thai":            {"carb": 52, "sugar": 8,  "GI": 62, "GL": 36},
    "spring_rolls":        {"carb": 30, "sugar": 4,  "GI": 50, "GL": 18},
    "dumplings":           {"carb": 35, "sugar": 3,  "GI": 55, "GL": 22},
    "tacos":               {"carb": 28, "sugar": 4,  "GI": 52, "GL": 16},
}

# 테이블에 없는 음식의 기본 영양 정보
DEFAULT_NUTRITION = {"carb": 30, "sugar": 5, "GI": 50, "GL": 15}

# Food-101 다운로드 실패 시 사용하는 더미 클래스 이름표
DUMMY_IDX_TO_NAME = {
    0: "짜장면",   1: "김치찌개", 2: "샐러드",   3: "치킨",   4: "피자",
    5: "비빔밥",   6: "짬뽕",     7: "떡볶이",   8: "돈까스", 9: "라면",
    10: "스테이크", 11: "파스타",  12: "초밥",    13: "카레",  14: "부대찌개",
    15: "순두부찌개", 16: "된장찌개", 17: "제육볶음", 18: "갈비찜", 19: "불고기",
    20: "족발",    21: "보쌈",    22: "곱창",    23: "막창",  24: "대창",
    25: "아이스크림", 26: "케이크",  27: "빵",      28: "커피",  29: "주스",
}


def build_idx_to_name(food101_classes):
    """클래스 인덱스 → 음식 이름 매핑을 생성한다.

    실제 Food-101 클래스 목록이 있으면 그것을, 없으면 더미 매핑을 반환.
    """
    if food101_classes:
        return {i: name for i, name in enumerate(food101_classes)}
    return dict(DUMMY_IDX_TO_NAME)


def save_nutrition_table(path):
    """영양 테이블을 JSON 으로 저장(산출물 기록용)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(NUTRITION_TABLE, f, ensure_ascii=False, indent=4)
    print(f"✅ {path} 저장 완료")

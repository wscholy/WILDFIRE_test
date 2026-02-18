import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors
import time
from io import BytesIO

# --- 시뮬레이션 물리 상수 및 로직 (원본 코드 유지) ---
neighbor = ((-1,-1), (-1,0), (-1,1), (0,-1), (0, 1), (1,-1), (1,0), (1,1))
empty, Tree_s, Tree_r, fire1, fire2, Greatfire, ash = 0, 1, 2, 3, 4, 5, -1
Tree_s_burning_time, Tree_r_burning_time = 0.7, 0.3
A, B, Y = 1.3, 1.0, 1.5
SPOT_PROB = 0.125

def _prob(p): return np.clip(p, 0.0, 1.0)

def get_wind_sets(direction: str):
    mapping = {
        "N":  ((-1,-1), (-1,0), (-1,1)), "NE": ((-1,0), (-1,1), (0,1)),
        "E":  ((-1,1), (0,1), (1,1)), "SE": ((0,1), (1,1), (1,0)),
        "S":  ((1,-1), (1,0), (1,1)), "SW": ((1,0), (1,-1), (0,-1)),
        "W":  ((-1,-1), (0,-1), (1,-1)), "NW": ((0,-1), (-1,-1), (-1,0)),
    }
    opp = {
        "N":  ((1,-1), (1,0), (1,1)), "NE": ((1,0), (1,-1), (0,-1)),
        "E":  ((-1,-1), (0,-1), (1,-1)), "SE": ((0,-1), (-1,-1), (-1,0)),
        "S":  ((-1,-1), (-1,0), (-1,1)), "SW": ((-1,0), (-1,1), (0,1)),
        "W":  ((-1,1), (0,1), (1,1)), "NW": ((0,1), (1,1), (1,0)),
    }
    if direction == "None": return tuple(), tuple()
    return mapping.get(direction, tuple()), opp.get(direction, tuple())

def wildfire_simulation_step(L, H, Pw, Ctot, Ts_spread, Tr_spread, landscape, tree_landscape, wind_plus, wind_minus):
    new_landscape = landscape.copy()
    new_landscape[landscape == Greatfire] = ash
    
    for i in range(1, L-1):
        for j in range(1, L-1):
            cur = landscape[i, j]
            # 비화 (Spotting)
            if cur == Greatfire and np.random.random() <= SPOT_PROB:
                dx, dy = np.random.randint(-8, 9), np.random.randint(-8, 9)
                nx, ny = i + dx, j + dy
                if 0 <= nx < L and 0 <= ny < L:
                    spread_p = Ts_spread if landscape[nx, ny] == Tree_s else Tr_spread
                    if landscape[nx, ny] in (Tree_s, Tree_r) and np.random.random() <= _prob(spread_p):
                        new_landscape[nx, ny] = fire1
            # 연소
            elif cur in (fire1, fire2):
                orig_tree = tree_landscape[i, j]
                burn_p = Tree_s_burning_time if orig_tree == Tree_s else Tree_r_burning_time
                new_landscape[i, j] = ash if np.random.random() <= burn_p else cur + 1
            # 확산
            elif cur in (Tree_s, Tree_r):
                spread = Ts_spread if cur == Tree_s else Tr_spread
                for dx, dy in neighbor:
                    if landscape[i+dx, j+dy] in (fire1, fire2, Greatfire):
                        if (dx, dy) in wind_plus: p = _prob(spread * (A - H) * (B + Pw * (Y - Ctot)))
                        elif (dx, dy) in wind_minus: p = _prob(spread * (A - H) * (B - Pw * (Y - Ctot)))
                        else: p = _prob(spread * (A - H))
                        if np.random.random() <= p:
                            new_landscape[i, j] = fire1; break
    return new_landscape

# --- UI 설정 ---
st.set_page_config(page_title="Wildfire Simulation", layout="wide")
st.title("🔥 산불 확산 시뮬레이션 모델")

with st.sidebar:
    st.header("📋 설정 파라미터")
    L = st.number_input("격자 크기 (L)", value=101, step=2)
    Cs = st.slider("침엽수 비율 (Cs)", 0.0, 1.0, 0.5)
    Ctot = st.slider("전체 식생 밀도 (Ctot)", 0.0, 1.0, 0.8)
    Pw = st.slider("바람 세기 (Pw)", 0.0, 1.0, 0.4)
    H = st.slider("습도 (H)", 0.0, 1.0, 0.4)
    Ts = st.slider("침엽수 확산율", 0.0, 1.0, 0.8)
    Tr = st.slider("활엽수 확산율", 0.0, 1.0, 0.2)
    wind_dir = st.selectbox("바람 방향", ["None","N","NE","E","SE","S","SW","W","NW"], index=7)
    
    max_frames = st.number_input("최대 프레임", value=120)
    interval = st.slider("프레임 간격 (ms)", 10, 500, 100)
    
    seed_mode = st.radio("시드 모드", ["Random", "Fixed"])
    seed_val = st.number_input("시드 값", value=12345) if seed_mode == "Fixed" else None

# --- 데이터 세션 관리 ---
if 'landscape' not in st.session_state:
    st.session_state.landscape = None
    st.session_state.tree_landscape = None
    st.session_state.history = []

col1, col2 = st.columns([2, 1])

# --- 메인 실행 로직 ---
with col1:
    map_display = st.empty()
    status = st.empty()

with col2:
    st.subheader("📊 시뮬레이션 통계")
    chart_display = st.empty()

if st.sidebar.button("🗺️ 맵 초기화 및 생성"):
    if seed_mode == "Fixed": np.random.seed(seed_val)
    else: np.random.seed(None)
    
    land = np.zeros((L, L))
    pos = [(i, j) for i in range(1, L-1) for j in range(1, L-1)]
    np.random.shuffle(pos)
    num_total = int(len(pos) * Ctot)
    num_s = int(num_total * Cs)
    
    mid = L // 2
    land[mid, mid] = Tree_s 
    for idx, (i, j) in enumerate(pos[:num_total]):
        if land[i, j] == 0:
            land[i, j] = Tree_s if idx < num_s else Tree_r
            
    st.session_state.landscape = land
    st.session_state.tree_landscape = land.copy()
    st.session_state.history = []
    
    fig, ax = plt.subplots()
    cmap = colors.ListedColormap(['gray','black','yellowgreen','darkgreen','orange','red','darkred'])
    norm = colors.BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)
    ax.imshow(land, cmap=cmap, norm=norm)
    ax.axis('off')
    map_display.pyplot(fig)
    plt.close(fig)

if st.sidebar.button("▶️ 시뮬레이션 시작"):
    if st.session_state.landscape is None:
        st.error("먼저 맵을 생성해주세요.")
    else:
        land = st.session_state.landscape.copy()
        tree_land = st.session_state.tree_landscape.copy()
        w_plus, w_minus = get_wind_sets(wind_dir)
        mid = L // 2
        land[mid, mid] = fire1
        
        cmap = colors.ListedColormap(['gray','black','yellowgreen','darkgreen','orange','red','darkred'])
        norm = colors.BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)

        for f in range(int(max_frames)):
            counts = {
                "frame": f,
                "Tree_s": np.count_nonzero(land == Tree_s),
                "Tree_r": np.count_nonzero(land == Tree_r),
                "Fire": np.count_nonzero(np.isin(land, [fire1, fire2, Greatfire])),
                "Ash": np.count_nonzero(land == ash)
            }
            st.session_state.history.append(counts)
            
            # 지도 업데이트
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.imshow(land, cmap=cmap, norm=norm)
            ax.set_title(f"Frame: {f}")
            ax.axis('off')
            map_display.pyplot(fig)
            plt.close(fig)
            
            # 차트 업데이트
            df_hist = pd.DataFrame(st.session_state.history)
            chart_display.line_chart(df_hist.set_index("frame"))
            
            # 시뮬레이션 스텝
            new_land = wildfire_simulation_step(L, H, Pw, Ctot, Ts, Tr, land, tree_land, w_plus, w_minus)
            if np.array_equal(land, new_land):
                status.success("시뮬레이션 종료: 더 이상 확산되지 않습니다.")
                break
            land = new_land
            time.sleep(interval / 1000)

# 데이터 다운로드
if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    csv = df.to_csv(index=False).encode('utf-8-sig')
    st.sidebar.download_button("📥 CSV 결과 다운로드", csv, "wildfire_result.csv", "text/csv")

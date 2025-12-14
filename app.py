import numpy as np
import pandas as pd
import math
import heapq # Using heapq for the Priority Queue implementation for efficiency
from collections import deque
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# --- 1. Data Definitions ---

NODES = {
    0: ("Main Gate", 72.64441162, 34.06817076),
    1: ("Clock Tower", 72.64518665, 34.06853819),
    2: ("Admin", 72.64384096, 34.06822645),
    3: ("AHA Auditorium", 72.64423934, 34.06974959),
    4: ("FCSE/ FEE", 72.64348974, 34.06952355),
    5: ("FCSE/ FEE", 72.64305999, 34.06876414),
    6: ("Tennis Court", 72.64238185, 34.06836558),
    7: ("Sports Ground", 72.64152529, 34.06894772),
    8: ("FES", 72.64206225, 34.06936555),
    9: ("FES", 72.64262561, 34.06970212),
    10: ("Academic Block", 72.6430675, 34.0702205),
    11: ("Academic Block", 72.64316676, 34.07053452),
    12: ("Library", 72.6436385, 34.07111185),
    13: ("FME", 72.64460331, 34.06955101),
    14: ("FMCE", 72.6452253, 34.07014423),
    15: ("Mosque", 72.6414004, 34.0694484),
    16: ("Guest House", 72.645999, 34.06869548),
    17: ("HBL Bank", 72.64629011, 34.06945418),
    18: ("Transport office", 72.6471283, 34.0694546),
    19: ("Tuc area", 72.6471184, 34.0700648),
    20: ("Tuc area", 72.64723833, 34.07076408),
    21: ("Cafe", 72.64372605, 34.06963965),
    22: ("Brabers Building", 72.64495761, 34.07150647),
    23: ("Incubation center", 72.64575473, 34.07166708),
    24: ("Graduate Hostel", 72.64489218, 34.07222031),
    25: ("New GH", 72.64571309, 34.07232143),
    26: ("New GH", 72.64603432, 34.07204423),
    27: ("Old GH", 72.64636269, 34.07176345),
    28: ("Old GH", 72.6468481, 34.07201091),
    29: ("Medical Center", 72.64665298, 34.0713875),
    30: ("Medical Center", 72.64681478, 34.07165876),
    31: ("Helipad", 72.64406114, 34.07268256),
    32: ("Faculty Club", 72.64268343, 34.07262808),
    33: ("C-types Houses", 72.64767139, 34.07262006),
    34: ("Bechelor Hostel", 72.6502388, 34.0740146),
    35: ("D-types Houses", 72.65119049, 34.07375826),
    36: ("Sports Complex", 72.6400504, 34.0681848),
    37: ("BasketBall Court", 72.6408476, 34.068232),
    38: ("Hostel 9", 72.64033551, 34.0687106),
    39: ("Hostel 10", 72.6395146, 34.06868086),
    40: ("Hostel 1", 72.64033551, 34.06907942),
    41: ("Hostel 2", 72.6395265, 34.06897234),
    42: ("Hostel 3", 72.64024033, 34.0698349),
    43: ("Hostel 4", 72.63936588, 34.0698111),
    44: ("Hostel 5", 72.64024033, 34.07010854),
    45: ("Hostel 6", 72.63936588, 34.07009069),
    46: ("Hostel 8", 72.64113625, 34.0702228),
    47: ("Central Mess", 72.64099581, 34.06996577),
}

ROAD_DATA = [
    ('Main Gate', 'Admin', 81.7011), ('Admin', 'Main Gate', 81.7011),
    ('Main Gate', 'AHA Auditorium', 147.0), ('AHA Auditorium', 'Main Gate', 147.0),
    ('Main Gate', 'Tennis Court', 243.633599), ('Tennis Court', 'Main Gate', 243.633599),
    ('Main Gate', 'Sports Ground', 244.0), ('Sports Ground', 'Main Gate', 244.0),
    ('Main Gate', 'FME', 200.99), ('FME', 'Main Gate', 200.99),
    ('Main Gate', 'FCSE/ FEE', 221.0435), ('FCSE/ FEE', 'Main Gate', 221.0435),
    ('Main Gate', 'Clock Tower', 124.465), ('Clock Tower', 'Main Gate', 124.465),
    ('Main Gate', 'FMCE', 287.88046), ('FMCE', 'Main Gate', 287.88046),
    ('Main Gate', 'Academic Block', 302.8757), ('Academic Block', 'Main Gate', 302.8757),
    ('Main Gate', 'FES', 299.0782), ('FES', 'Main Gate', 299.0782),
    ('Main Gate', 'HBL Bank', 281.699504), ('HBL Bank', 'Main Gate', 281.699504),
    ('Main Gate', 'Guest House', 343.247114), ('Guest House', 'Main Gate', 343.247114),
    ('Main Gate', 'New GH', 580.645637), ('New GH', 'Main Gate', 580.645637),
    ('Main Gate', 'Tuc area', 411.37), ('Tuc area', 'Main Gate', 411.37),
    ('AHA Auditorium', 'FME', 40.76), ('FME', 'AHA Auditorium', 40.76),
    ('AHA Auditorium', 'FCSE/ FEE', 43.58), ('FCSE/ FEE', 'AHA Auditorium', 43.58),
    ('AHA Auditorium', 'FMCE', 77.88), ('FMCE', 'AHA Auditorium', 77.88),
    ('AHA Auditorium', 'FES', 114.59), ('FES', 'AHA Auditorium', 114.59),
    ('AHA Auditorium', 'Academic Block', 98.54), ('Academic Block', 'AHA Auditorium', 98.54),
    ('Hostel 10', 'Hostel 2', 30.45), ('Hostel 2', 'Hostel 10', 30.45),
    ('Hostel 9', 'Hostel 1', 15.91), ('Hostel 1', 'Hostel 9', 15.91),
    ('Hostel 3', 'Hostel 5', 25.0), ('Hostel 5', 'Hostel 3', 25.0),
    ('Hostel 4', 'Hostel 6', 25.0), ('Hostel 6', 'Hostel 4', 25.0),
    ('Hostel 1', 'Hostel 3', 203.64), ('Hostel 3', 'Hostel 1', 203.64),
    ('Hostel 5', 'Hostel 8', 84.18), ('Hostel 8', 'Hostel 5', 84.18),
    ('Hostel 1', 'Hostel 8', 208.32), ('Hostel 8', 'Hostel 1', 208.32),
    ('Hostel 8', 'Central Mess', 7.43), ('Central Mess', 'Hostel 8', 7.43),
    ('Central Mess', 'Academic Block', 228.62), ('Academic Block', 'Central Mess', 228.62),
    ('Academic Block', 'Library', 146.77), ('Library', 'Academic Block', 146.77),
    ('Library', 'Brabers Building', 101.45), ('Brabers Building', 'Library', 101.45),
    ('Brabers Building', 'Incubation center', 56.63), ('Incubation center', 'Brabers Building', 56.63),
    ('Incubation center', 'Graduate Hostel', 133.0), ('Graduate Hostel', 'Incubation center', 133.0),
    ('Graduate Hostel', 'Helipad', 156.97), ('Helipad', 'Graduate Hostel', 156.97),
    ('Helipad', 'Faculty Club', 156.97), ('Faculty Club', 'Helipad', 156.97),
    ('Faculty Club', 'Sports Complex', 110.0), ('Sports Complex', 'Faculty Club', 110.0),
    ('Sports Complex', 'BasketBall Court', 100.0), ('BasketBall Court', 'Sports Complex', 100.0),
    ('BasketBall Court', 'Mosque', 140.0), ('Mosque', 'BasketBall Court', 140.0),
    ('Mosque', 'Sports Ground', 54.0), ('Sports Ground', 'Mosque', 54.0),
    ('Mosque', 'Hostel 4', 160.0), ('Hostel 4', 'Mosque', 160.0),
    ('Sports Ground', 'Hostel 10', 89.0), ('Hostel 10', 'Sports Ground', 89.0),
    ('Sports Ground', 'Hostel 9', 110.0), ('Hostel 9', 'Sports Ground', 110.0),
    ('FCSE/ FEE', 'Cafe', 60.0), ('Cafe', 'FCSE/ FEE', 60.0),
    ('Cafe', 'FME', 40.0), ('FME', 'Cafe', 40.0)
]

# Create a mapping from node name to (long, lat)
NODE_COORDS = {name: (long, lat) for id, (name, long, lat) in NODES.items()}

def build_graph(road_data):
    """Converts the road data list into an adjacency list (dictionary)."""
    graph = {}
    for start, end, weight in road_data:
        if start not in graph:
            graph[start] = {}
        # Store neighbor and the weight/distance to that neighbor
        graph[start][end] = weight
    return graph

# Global graph structure
CAMPUS_GRAPH = build_graph(ROAD_DATA)

# --- 2. Utility Functions (Heuristic, Path Reconstruction) ---

def heuristic(node1_name, node2_name):
    """
    Calculates the straight-line distance (Euclidean/haversine approximation)
    between two nodes based on their coordinates. This serves as the h(n)
    for A* and the priority for GBFS.
    """
    try:
        long1, lat1 = NODE_COORDS[node1_name]
        long2, lat2 = NODE_COORDS[node2_name]
    except KeyError:
        return float('inf') # Should not happen if data is clean

    # Using simple Euclidean distance based on coordinates, scaled for relevance
    d_long = long1 - long2
    d_lat = lat1 - lat2
    # Scaling factor to make the heuristic roughly comparable to the edge weights
    return math.sqrt(d_long**2 + d_lat**2) * 10000 

def reconstruct_path(came_from, end_node):
    """Reconstructs the path from the 'came_from' dictionary."""
    path = []
    current = end_node
    while current is not None:
        path.append(current)
        current = came_from.get(current)
    path.reverse()
    return path

def calculate_path_distance(path, graph):
    """Calculates the total distance of a reconstructed path."""
    distance = 0.0
    for i in range(len(path) - 1):
        start = path[i]
        end = path[i+1]
        distance += graph[start].get(end, 0.0)
    return distance

# --- 3. Pathfinding Algorithms (Manual Implementation) ---

# Using heapq for a custom Priority Queue
class PriorityQueue:
    """Wrapper around heapq for use in Dijkstra's/A*."""
    def __init__(self):
        # Heap stores tuples: (priority, item)
        self.elements = []
    
    def is_empty(self):
        return not self.elements
    
    def push(self, item, priority):
        heapq.heappush(self.elements, (priority, item))
        
    def pop(self):
        # Returns the item with the smallest priority
        return heapq.heappop(self.elements)[1]


def dijkstra_search(start, end, graph):
    """
    Dijkstra's Algorithm: Finds the shortest path in a weighted graph.
    Uses distance from start (g_score) as the priority.
    """
    pq = PriorityQueue()
    pq.push(start, 0)
    
    # Cost from start to current node
    distances = {node: float('inf') for node in graph}
    distances[start] = 0
    
    # Tracks the path
    came_from = {node: None for node in graph}

    while not pq.is_empty():
        current = pq.pop()

        if current == end:
            break
        
        if current in graph:
            for neighbor, weight in graph[current].items():
                new_distance = distances[current] + weight
                
                if new_distance < distances.get(neighbor, float('inf')):
                    distances[neighbor] = new_distance
                    came_from[neighbor] = current
                    pq.push(neighbor, new_distance)
    
    path = reconstruct_path(came_from, end)
    distance = distances.get(end, 0.0)
    
    return path, distance


def a_star_search(start, end, graph):
    """
    A* Search: Finds the shortest path using g_score + h_score.
    Priority is f_score = g_score + h_score.
    """
    pq = PriorityQueue()
    pq.push(start, 0) # Priority is f_score (g_score + h_score)
    
    # Cost from start to current node (g_score)
    g_scores = {node: float('inf') for node in graph}
    g_scores[start] = 0
    
    # Tracks the path
    came_from = {node: None for node in graph}
    
    while not pq.is_empty():
        current = pq.pop()

        if current == end:
            break
        
        if current in graph:
            for neighbor, weight in graph[current].items():
                # Tentative g_score is the distance traveled so far (g_score[current]) + segment cost
                tentative_g_score = g_scores[current] + weight
                
                if tentative_g_score < g_scores.get(neighbor, float('inf')):
                    # This is the better path so far. Record it.
                    came_from[neighbor] = current
                    g_scores[neighbor] = tentative_g_score
                    
                    # Calculate f_score (g_score + h_score) for priority
                    h_score = heuristic(neighbor, end)
                    f_score = tentative_g_score + h_score
                    pq.push(neighbor, f_score)
    
    path = reconstruct_path(came_from, end)
    distance = g_scores.get(end, 0.0)

    return path, distance


def greedy_best_first_search(start, end, graph):
    """
    Greedy Best-First Search (GBFS): Uses only the heuristic (h_score) as priority.
    Not guaranteed to find the shortest path, but often fast.
    """
    pq = PriorityQueue()
    pq.push(start, heuristic(start, end)) # Priority is h_score only
    
    came_from = {node: None for node in graph}
    came_from[start] = None
    
    visited = {start}
    
    while not pq.is_empty():
        current = pq.pop()

        if current == end:
            break
        
        if current in graph:
            for neighbor in graph[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    came_from[neighbor] = current
                    h_score = heuristic(neighbor, end)
                    pq.push(neighbor, h_score)
    
    path = reconstruct_path(came_from, end)
    distance = calculate_path_distance(path, graph)

    return path, distance


def bfs_search(start, end, graph):
    """
    Breadth-First Search (BFS): Finds the shortest path in terms of segments (unweighted).
    Uses a standard queue (deque).
    """
    queue = deque([start])
    came_from = {start: None}
    
    while queue:
        current = queue.popleft()

        if current == end:
            break
        
        if current in graph:
            for neighbor in graph[current]:
                if neighbor not in came_from:
                    came_from[neighbor] = current
                    queue.append(neighbor)
    
    path = reconstruct_path(came_from, end)
    # BFS finds the path with the fewest steps. We calculate the weighted distance post-hoc.
    distance = calculate_path_distance(path, graph)

    return path, distance


def dfs_search(start, end, graph):
    """
    Depth-First Search (DFS): Finds *a* path, prioritizing depth. Not guaranteed to be shortest.
    Uses a stack (list in Python).
    """
    stack = [start]
    came_from = {start: None}
    visited = {start}
    
    while stack:
        current = stack.pop()

        if current == end:
            break
        
        if current in graph:
            # Iterate through neighbors in a consistent order (e.g., sorted)
            for neighbor in sorted(graph[current].keys(), reverse=True): # Reverse ensures a consistent order
                if neighbor not in visited:
                    visited.add(neighbor)
                    came_from[neighbor] = current
                    stack.append(neighbor)
    
    path = reconstruct_path(came_from, end)
    # Calculate the weighted distance of the found path
    distance = calculate_path_distance(path, graph)

    return path, distance


def run_streamlit_app():
    """Defines the Streamlit user interface and calls the pathfinding functions."""
    # Modern, clean design
    st.set_page_config(page_title="Campus Navigator", page_icon="🗺️", layout="wide", initial_sidebar_state="expanded")
    
    # Minimalist CSS with improved color contrast
    st.markdown(
        """
        <style>
            * { margin: 0; padding: 0; }
            body, .main, [data-testid="stAppViewContainer"] {
                background: linear-gradient(135deg, #f5f7fa 0%, #e9ecef 100%) !important;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #2d3748 0%, #1a202c 100%) !important;
            }
            [data-testid="stSidebar"] * {
                color: #ffffff !important;
            }
            [data-testid="stSidebar"] p, 
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] span,
            [data-testid="stSidebar"] div {
                color: #ffffff !important;
            }
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3,
            [data-testid="stSidebar"] h4 {
                color: #ffffff !important;
            }
            .block-container {
                padding-top: 1rem;
                padding-bottom: 1rem;
            }
            .card {
                background: white;
                border-radius: 12px;
                padding: 20px;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
                border: 1px solid #e9ecef;
                margin-bottom: 16px;
                transition: box-shadow 0.3s ease;
            }
            .card:hover {
                box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
            }
            h1, h2, h3, h4, p, span, div {
                color: #1a202c !important;
            }
            h1 { font-size: 32px; margin-bottom: 8px; font-weight: 700; }
            h2 { font-size: 24px; margin-top: 24px; margin-bottom: 16px; font-weight: 700; }
            h3 { font-size: 18px; margin-top: 16px; margin-bottom: 12px; font-weight: 700; }
            h4 { font-size: 16px; font-weight: 600; }
            .subtitle { color: #4a5568 !important; font-size: 14px; margin-bottom: 24px; }
            .metric-box {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white !important;
                padding: 20px;
                border-radius: 12px;
                text-align: center;
            }
            .metric-box.alt { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
            .metric-box.success { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); }
            .metric-label { font-size: 12px; opacity: 1; text-transform: uppercase; letter-spacing: 1px; color: white !important; font-weight: 600; }
            .metric-value { font-size: 28px; font-weight: 700; margin-top: 8px; color: white !important; }
            .tag {
                display: inline-block;
                padding: 6px 12px;
                background: #edf2f7;
                color: #2d3748 !important;
                border-radius: 20px;
                font-size: 12px;
                font-weight: 600;
                margin-right: 8px;
                margin-bottom: 8px;
            }
            .tag.success { background: #c6f6d5; color: #22543d !important; }
            .tag.warning { background: #feebc8; color: #7c2d12 !important; }
            .tag.info { background: #bee3f8; color: #2c5282 !important; }
            .path-step {
                padding: 12px;
                background: #f7fafc;
                border-left: 4px solid #667eea;
                margin-bottom: 8px;
                border-radius: 4px;
                color: #1a202c !important;
            }
            .button-primary {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 10px 20px;
                border: none;
                border-radius: 8px;
                cursor: pointer;
                font-weight: 600;
                transition: transform 0.2s ease;
            }
            .button-primary:hover { transform: translateY(-2px); }
            .sidebar-header { color: #ffffff !important; font-weight: 700; font-size: 18px; margin-bottom: 16px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Header
    st.markdown("<h1>🗺️ Campus Navigator</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Interactive pathfinding and route optimization with ML insights</p>", unsafe_allow_html=True)

    # Sidebar configuration
    with st.sidebar:
        st.markdown("<div class='sidebar-header'>Route Planner</div>", unsafe_allow_html=True)
        
        # Get all node names for the dropdowns
        node_names = sorted([name for id, (name, long, lat) in NODES.items()])
        
        # 1. Starting Point
        start_node = st.selectbox(
            "📍 Start Location",
            node_names,
            index=node_names.index('Main Gate') if 'Main Gate' in node_names else 0,
            key="start_select"
        )
        
        # 2. End Point
        end_node = st.selectbox(
            "🎯 Destination",
            node_names,
            index=node_names.index('Library') if 'Library' in node_names else 0,
            key="end_select"
        )
        
        # 3. Algorithm Selection
        algorithm_options = {
            "Dijkstra's (Optimal Distance)": dijkstra_search,
            "A* Search (Heuristic-Guided)": a_star_search,
            "Greedy Best-First (Fastest)": greedy_best_first_search,
            "BFS (Fewest Segments)": bfs_search,
            "DFS (Exploration)": dfs_search,
        }
        
        selected_algorithm_name = st.selectbox(
            "⚙️ Algorithm",
            list(algorithm_options.keys()),
            key="algo_select"
        )
        
        selected_algorithm_func = algorithm_options[selected_algorithm_name]
        
        st.divider()
        
        # Quick info
        st.markdown("<p style='color: #1a202c; font-weight: 700; margin-top: 12px;'>Route Summary</p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: #2d3748; font-size: 14px;'>From: <strong>{start_node}</strong></p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: #2d3748; font-size: 14px;'>To: <strong>{end_node}</strong></p>", unsafe_allow_html=True)
    
    # Main content
    if start_node == end_node:
        st.warning("⚠️ Please select different start and end points.")
        return

    try:
        # Run the selected algorithm
        with st.spinner(f"🔄 Calculating route using {selected_algorithm_name}..."):
            path, distance = selected_algorithm_func(start_node, end_node, CAMPUS_GRAPH)
        
        # Check for a valid path
        if path and len(path) > 1 and distance != float('inf'):
            
            # --- Path Metrics Row ---
            st.markdown("<h3>Route Overview</h3>", unsafe_allow_html=True)
            col1, col2, col3 = st.columns(3, gap="small")
            
            with col1:
                st.markdown(
                    f"""
                    <div class='metric-box'>
                        <div class='metric-label'>Total Distance</div>
                        <div class='metric-value'>{distance:.1f}</div>
                        <div class='metric-label' style='margin-top: 4px;'>units</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            with col2:
                st.markdown(
                    f"""
                    <div class='metric-box alt'>
                        <div class='metric-label'>Segments</div>
                        <div class='metric-value'>{len(path) - 1}</div>
                        <div class='metric-label' style='margin-top: 4px;'>stops</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            with col3:
                avg_segment = distance / (len(path) - 1) if len(path) > 1 else 0
                st.markdown(
                    f"""
                    <div class='metric-box success'>
                        <div class='metric-label'>Avg Segment</div>
                        <div class='metric-value'>{avg_segment:.1f}</div>
                        <div class='metric-label' style='margin-top: 4px;'>per stop</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            # --- Algorithm Info ---
            algo_info = {
                "Dijkstra's (Optimal Distance)": "Guaranteed shortest path. Explores all connected nodes.",
                "A* Search (Heuristic-Guided)": "Fastest optimal path. Uses heuristic guidance.",
                "Greedy Best-First (Fastest)": "Quick approximation. Not always optimal.",
                "BFS (Fewest Segments)": "Minimizes number of stops regardless of distance.",
                "DFS (Exploration)": "General exploration method. May not be shortest.",
            }
            
            st.markdown(f"<div class='card'><strong>ℹ️ Algorithm:</strong> {algo_info.get(selected_algorithm_name, '')}</div>", unsafe_allow_html=True)
            
            # --- Path Visualization ---
            st.markdown("<h3>Detailed Route</h3>", unsafe_allow_html=True)
            
            # Create path steps
            path_col1, path_col2 = st.columns([2, 1])
            
            with path_col1:
                for i, node in enumerate(path):
                    if i == 0:
                        st.markdown(f"<div class='path-step'><strong>🟢 START: {node}</strong></div>", unsafe_allow_html=True)
                    elif i == len(path) - 1:
                        st.markdown(f"<div class='path-step'><strong>🔴 END: {node}</strong></div>", unsafe_allow_html=True)
                    else:
                        segment_dist = CAMPUS_GRAPH.get(path[i-1], {}).get(node, 0.0)
                        st.markdown(f"<div class='path-step'>→ {node} <span style='color: #a0aec0;'>(+{segment_dist:.1f} units)</span></div>", unsafe_allow_html=True)
            
            with path_col2:
                # Summary tags
                st.markdown(f"<span class='tag success'>✓ Optimal</span>", unsafe_allow_html=True)
                st.markdown(f"<span class='tag info'>{len(path)} locations</span>", unsafe_allow_html=True)
            
            # --- Detailed Table ---
            with st.expander("📊 Detailed Route Table", expanded=False):
                path_df_data = []
                current_distance = 0
                for i in range(len(path)):
                    node_name = path[i]
                    long, lat = NODE_COORDS[node_name]
                    
                    segment_distance = 0
                    if i > 0:
                        prev_node = path[i-1]
                        segment_distance = CAMPUS_GRAPH.get(prev_node, {}).get(node_name, 0.0)
                        current_distance += segment_distance
                        
                    path_df_data.append({
                        "Step": i + 1,
                        "Location": node_name,
                        "Segment (units)": f"{segment_distance:.2f}" if i > 0 else "—",
                        "Cumulative (units)": f"{current_distance:.2f}"
                    })
                
                st.dataframe(pd.DataFrame(path_df_data), use_container_width=True, hide_index=True)
                
        else:
            st.error("❌ No path could be found between the selected points with this algorithm.")

    except Exception as e:
        st.error(f"❌ An error occurred: {e}")


    # --- ML Component with Map Visualization ---
    
    st.divider()
    st.markdown("<h2>🧠 Machine Learning Analysis</h2>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle' style='color: #4a5568 !important;'>Route classification and optimization insights</p>", unsafe_allow_html=True)
    
    col_ml1, col_ml2 = st.columns(2)
    
    with col_ml1:
        st.markdown(
            """
            <div class='card'>
            <h4 style='color: #1a202c !important;'>About This Model</h4>
            <p style='color: #2d3748 !important; font-size: 14px;'>A Decision Tree Classifier predicts the optimal route type based on pathfinding metrics:</p>
            <ul style='color: #2d3748 !important; font-size: 14px;'>
                <li><strong>Optimal Distance:</strong> Shortest path by units</li>
                <li><strong>Optimal Segments:</strong> Fewest number of stops</li>
                <li><strong>Balanced Route:</strong> Trade-off between distance and segments</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    with col_ml2:
        st.markdown(
            """
            <div class='card'>
            <h4 style='color: #1a202c !important;'>Training Process</h4>
            <p style='color: #2d3748 !important; font-size: 14px;'>The model is trained on all possible routes in the campus graph using features like:</p>
            <ul style='color: #2d3748 !important; font-size: 14px;'>
                <li>A* distance vs BFS distance</li>
                <li>Path segment counts</li>
                <li>Distance differences</li>
                <li>Start/end location encoding</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    if st.button("🚀 Train ML Model & Show Map Visualization", use_container_width=True, type="primary"):
        with st.spinner("⏳ Training model... This may take a moment"):
            # Capture training output
            import io
            from contextlib import redirect_stdout

            f = io.StringIO()
            with redirect_stdout(f):
                model_data = train_and_get_ml_model(CAMPUS_GRAPH)
            
            training_output = f.getvalue()
            
            if model_data:
                model, X_test, y_test, y_pred, le_start, le_end, scaler, df = model_data
                accuracy = accuracy_score(y_test, y_pred)
                
                # --- Results Section ---
                st.markdown("<h3>📈 Model Performance</h3>", unsafe_allow_html=True)
                
                perf_col1, perf_col2, perf_col3 = st.columns(3)
                
                with perf_col1:
                    st.markdown(
                        f"""
                        <div class='metric-box success'>
                            <div class='metric-label'>Accuracy</div>
                            <div class='metric-value'>{accuracy * 100:.1f}%</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                with perf_col2:
                    st.markdown(
                        f"""
                        <div class='metric-box'>
                            <div class='metric-label'>Test Samples</div>
                            <div class='metric-value'>{len(X_test)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                with perf_col3:
                    st.markdown(
                        f"""
                        <div class='metric-box alt'>
                            <div class='metric-label'>Total Routes</div>
                            <div class='metric-value'>{len(df)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                # Classification Report
                with st.expander("📋 Detailed Classification Report", expanded=True):
                    report_text = classification_report(y_test, y_pred, zero_division=0)
                    
                    # Create a cleaner HTML table for the report
                    st.markdown(
                        f"""
                        <div style='background-color: #ffffff; padding: 15px; border-radius: 8px; border: 1px solid #e0e0e0;'>
                            <pre style='color: #1a202c; font-size: 12px; font-family: "Courier New", monospace; overflow-x: auto; margin: 0;'>{report_text}</pre>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                # --- Campus Map Visualization ---
                st.markdown("<h3 style='color: #1a202c !important;'>🗺️ Campus Map Visualization</h3>", unsafe_allow_html=True)
                
                # Create interactive map with nodes using scatter plot (more reliable)
                fig = create_campus_map_scatter(df)
                st.plotly_chart(fig, use_container_width=True)
                
                # --- Route Type Distribution ---
                st.markdown("<h3 style='color: #1a202c !important;'>📊 Route Type Distribution</h3>", unsafe_allow_html=True)
                
                dist_col1, dist_col2 = st.columns(2)
                
                with dist_col1:
                    route_counts = df['Route_Type'].value_counts()
                    fig_dist = px.pie(
                        values=route_counts.values,
                        names=route_counts.index,
                        title="Routes by Type",
                        color_discrete_sequence=['#667eea', '#f093fb', '#4facfe']
                    )
                    fig_dist.update_layout(
                        font=dict(size=12, color='#1a202c'),
                        paper_bgcolor='white',
                        plot_bgcolor='white'
                    )
                    fig_dist.update_traces(textinfo="label+percent")
                    st.plotly_chart(fig_dist, use_container_width=True)
                
                with dist_col2:
                    # Sample predictions
                    st.markdown("<div class='card'><h4 style='color: #1a202c !important;'>Sample Predictions</h4></div>", unsafe_allow_html=True)
                    
                    sample_indices = np.random.choice(len(X_test), min(5, len(X_test)), replace=False)
                    for idx in sample_indices:
                        pred = y_pred[idx]
                        actual = y_test.iloc[idx]
                        match = "✓" if pred == actual else "✗"
                        st.markdown(f"<p style='margin: 8px 0; color: #2d3748 !important;'>{match} Predicted: <strong>{pred}</strong></p>", unsafe_allow_html=True)
                
                # Training logs
                with st.expander("📝 Training Logs", expanded=False):
                    st.text(training_output)
            else:
                st.error("Could not train the model. Check the training logs above.")


def create_campus_map(df, model, X_test, y_test, y_pred, le_start, le_end):
    """Creates an interactive Plotly map visualization of the campus."""
    
    # Create figure
    fig = go.Figure()
    
    # Add roads as lines first (so they appear behind nodes)
    for start, end, distance in ROAD_DATA:
        if start in NODE_COORDS and end in NODE_COORDS:
            start_lon, start_lat = NODE_COORDS[start]
            end_lon, end_lat = NODE_COORDS[end]
            
            fig.add_trace(go.Scattergeo(
                lon=[start_lon, end_lon],
                lat=[start_lat, end_lat],
                mode='lines',
                line=dict(width=2, color='rgba(100, 100, 100, 0.4)'),
                hovertemplate=f"<b>{start} → {end}</b><br>Distance: {distance:.2f} units<extra></extra>",
                showlegend=False,
                name=f"{start} → {end}"
            ))
    
    # Add nodes to map
    for node_id, (node_name, lon, lat) in NODES.items():
        fig.add_trace(go.Scattergeo(
            lon=[lon],
            lat=[lat],
            mode='markers+text',
            text=[node_name],
            textposition="top center",
            textfont=dict(size=8, color='#1a202c'),
            marker=dict(
                size=12,
                color='#667eea',
                opacity=0.9,
                line=dict(color='white', width=2)
            ),
            hovertemplate=f"<b>{node_name}</b><br>Longitude: {lon:.4f}<br>Latitude: {lat:.4f}<extra></extra>",
            showlegend=False
        ))
    
    # Update layout with better map styling
    fig.update_layout(
        title=dict(
            text="🗺️ Campus Navigation Map - All Locations & Routes",
            font=dict(size=20, color='#1a202c'),
            x=0.5,
            xanchor='center'
        ),
        geo=dict(
            projection_type='scattergeo',
            center=dict(
                lon=72.643,
                lat=34.0695
            ),
            visible=True,
            showland=False,
            showocean=False,
            showcountries=False,
            showlakes=False,
            bgcolor='#e8f4f8'
        ),
        height=650,
        margin=dict(l=0, r=0, t=60, b=0),
        template='plotly_light',
        hovermode='closest',
        paper_bgcolor='white',
        plot_bgcolor='#f8f9fa'
    )
    
    return fig


def create_campus_map_scatter(df):
    """Creates a scatter plot campus map visualization."""
    
    # Create figure using scatter plot
    fig = go.Figure()
    
    # Add roads as lines
    for start, end, distance in ROAD_DATA:
        if start in NODE_COORDS and end in NODE_COORDS:
            start_lon, start_lat = NODE_COORDS[start]
            end_lon, end_lat = NODE_COORDS[end]
            
            fig.add_trace(go.Scatter(
                x=[start_lon, end_lon],
                y=[start_lat, end_lat],
                mode='lines',
                line=dict(width=1, color='rgba(150, 150, 150, 0.3)'),
                hovertext=f"{start} → {end} ({distance:.2f} units)",
                showlegend=False,
                name=f"{start} → {end}"
            ))
    
    # Add nodes as scatter points
    node_names = []
    node_lons = []
    node_lats = []
    
    for node_id, (node_name, lon, lat) in NODES.items():
        node_names.append(node_name)
        node_lons.append(lon)
        node_lats.append(lat)
    
    fig.add_trace(go.Scatter(
        x=node_lons,
        y=node_lats,
        mode='markers+text',
        text=node_names,
        textposition="top center",
        textfont=dict(size=7, color='#1a202c'),
        marker=dict(
            size=10,
            color='#667eea',
            opacity=0.85,
            line=dict(color='white', width=1.5)
        ),
        hovertext=node_names,
        showlegend=False
    ))
    
    # Update layout
    fig.update_layout(
        title="🗺️ Campus Navigation Map - All Locations & Routes",
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        hovermode='closest',
        height=600,
        template='plotly_white',
        paper_bgcolor='white',
        plot_bgcolor='#f8f9fa',
        font=dict(size=11, color='#1a202c'),
        margin=dict(l=60, r=20, t=60, b=60),
        xaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='#e0e0e0',
            zeroline=False
        ),
        yaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='#e0e0e0',
            zeroline=False
        )
    )
    
    return fig


def train_and_get_ml_model(graph):
    """
    Trains the ML model and returns model data for visualization.
    """
    print("\n--- Route Classification ML Model Training ---")
    
    all_nodes = list(NODE_COORDS.keys())
    data = []
    
    # Generate data by running pathfinding for all unique pairs
    for i in range(len(all_nodes)):
        for j in range(len(all_nodes)):
            if i == j: continue

            start = all_nodes[i]
            end = all_nodes[j]
            
            # Use A* (optimal distance) and BFS (optimal segments) for feature comparison
            path_astar, dist_astar = a_star_search(start, end, graph)
            path_bfs, dist_bfs = bfs_search(start, end, graph)
            
            if len(path_astar) > 1 and len(path_bfs) > 1:
                features = [
                    start, 
                    end, 
                    dist_astar, 
                    dist_bfs, 
                    abs(dist_astar - dist_bfs),
                    len(path_astar) - 1,
                    len(path_bfs) - 1
                ]
                
                # Label
                if dist_astar < dist_bfs * 0.95:
                    label = 'Optimal_Distance'
                elif (len(path_bfs) - 1) < (len(path_astar) - 1):
                    label = 'Optimal_Segments'
                else:
                    label = 'Balanced_Route'
                
                data.append(features + [label])

    # Create DataFrame
    df = pd.DataFrame(data, columns=['Start', 'End', 'Dist_Astar', 'Dist_BFS', 'Dist_Diff', 'Seg_Astar', 'Seg_BFS', 'Route_Type'])

    if df.empty:
        print("Not enough interconnected nodes to train the ML model.")
        return None

    # --- Preprocessing ---
    le_start = LabelEncoder()
    le_end = LabelEncoder()
    df['Start_Encoded'] = le_start.fit_transform(df['Start'])
    df['End_Encoded'] = le_end.fit_transform(df['End'])
    
    scaler = StandardScaler()
    numerical_features = ['Dist_Astar', 'Dist_BFS', 'Dist_Diff', 'Seg_Astar', 'Seg_BFS']
    df[numerical_features] = scaler.fit_transform(df[numerical_features])

    X = df[['Start_Encoded', 'End_Encoded'] + numerical_features]
    y = df['Route_Type']

    # --- Training ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    print(f"Total data samples generated: {len(X)}")
    print(f"Training set size: {len(X_train)} | Testing set size: {len(X_test)}")

    # Decision Tree Classifier
    model = DecisionTreeClassifier(random_state=42, max_depth=5)
    model.fit(X_train, y_train)

    # --- Evaluation ---
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nModel: Decision Tree Classifier")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return model, X_test, y_test, y_pred, le_start, le_end, scaler, df



# The original main execution block should be replaced with this:
if __name__ == "__main__":
    # The setup of the graph and nodes remains outside the function
    # The rest of the script is the pathfinding functions, followed by this block
    run_streamlit_app()

# --- Main Execution Block ---

# if __name__ == "__main__":
#     start_node = 'Main Gate'
#     end_node = 'Library'
    
#     # Example Pathfinding Runs
#     print("--- GIK Campus Pathfinding Results ---")

#     # 1. Dijkstra's (Optimal Distance)
#     path_d, dist_d = dijkstra_search(start_node, end_node, CAMPUS_GRAPH)
#     print(f"\n[Dijkstra's] Path from {start_node} to {end_node}:")
#     print(f"  Path: {' -> '.join(path_d)}")
#     print(f"  Distance: {dist_d:.2f} units | Segments: {len(path_d)-1}")
    
#     # 2. A* Search (Optimal Distance, Heuristic-guided)
#     path_a, dist_a = a_star_search(start_node, end_node, CAMPUS_GRAPH)
#     print(f"\n[A* Search] Path from {start_node} to {end_node}:")
#     print(f"  Path: {' -> '.join(path_a)}")
#     print(f"  Distance: {dist_a:.2f} units | Segments: {len(path_a)-1}")
    
#     # 3. Greedy Best-First Search (Approximate/Fastest Heuristic)
#     path_g, dist_g = greedy_best_first_search(start_node, end_node, CAMPUS_GRAPH)
#     print(f"\n[GBFS] Path from {start_node} to {end_node}:")
#     print(f"  Path: {' -> '.join(path_g)}")
#     print(f"  Distance: {dist_g:.2f} units | Segments: {len(path_g)-1}")
    
#     # 4. Breadth-First Search (Fewest Segments)
#     path_b, dist_b = bfs_search(start_node, end_node, CAMPUS_GRAPH)
#     print(f"\n[BFS] Path from {start_node} to {end_node}:")
#     print(f"  Path: {' -> '.join(path_b)}")
#     print(f"  Distance: {dist_b:.2f} units | Segments: {len(path_b)-1}")
    
#     # 5. Depth-First Search (Exploration)
#     path_f, dist_f = dfs_search(start_node, end_node, CAMPUS_GRAPH)
#     print(f"\n[DFS] Path from {start_node} to {end_node}:")
#     print(f"  Path: {' -> '.join(path_f)}")
#     print(f"  Distance: {dist_f:.2f} units | Segments: {len(path_f)-1}")

#     # Run the ML Classification task
#     run_ml_classification(CAMPUS_GRAPH)
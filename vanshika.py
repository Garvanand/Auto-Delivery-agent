"""
Autonomous Delivery Agent - CSA2001 Project 1
A comprehensive implementation of path planning algorithms for package delivery
"""

import heapq
import random
import time
import json
import argparse
import os
import csv
from collections import deque
from typing import List, Tuple, Dict, Optional, Set
from dataclasses import dataclass
from enum import Enum
import math

try:
    import matplotlib.pyplot as plt
    from matplotlib import animation
    MATPLOTLIB_AVAILABLE = True
except Exception:
    MATPLOTLIB_AVAILABLE = False

class CellType(Enum):
    EMPTY = 0
    OBSTACLE = 1
    START = 2
    GOAL = 3
    MOVING_OBSTACLE = 4

@dataclass
class State:
    x: int
    y: int
    time: int = 0
    
    def __hash__(self):
        return hash((self.x, self.y, self.time))
    
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y and self.time == other.time

@dataclass
class MovingObstacle:
    positions: List[Tuple[int, int]]
    period: int
    
    def get_position(self, time: int) -> Tuple[int, int]:
        return self.positions[time % self.period]

class GridWorld:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.grid = [[1 for _ in range(width)] for _ in range(height)]  # terrain costs
        self.obstacles = set()
        self.start = None
        self.goal = None
        self.moving_obstacles: List[MovingObstacle] = []
    
    def load_from_file(self, filename: str):
        """Load grid from file format"""
        with open(filename, 'r') as f:
            data = json.load(f)
        
        self.width = data['width']
        self.height = data['height']
        self.grid = data['terrain_costs']
        self.obstacles = set(map(tuple, data['obstacles']))
        self.start = tuple(data['start'])
        self.goal = tuple(data['goal'])
        
        if 'moving_obstacles' in data:
            self.moving_obstacles = []
            for mo_data in data['moving_obstacles']:
                mo = MovingObstacle(
                    positions=[tuple(pos) for pos in mo_data['positions']],
                    period=mo_data['period']
                )
                self.moving_obstacles.append(mo)
    
    def save_to_file(self, filename: str):
        """Save grid to file"""
        data = {
            'width': self.width,
            'height': self.height,
            'terrain_costs': self.grid,
            'obstacles': list(self.obstacles),
            'start': self.start,
            'goal': self.goal,
            'moving_obstacles': [
                {
                    'positions': mo.positions,
                    'period': mo.period
                } for mo in self.moving_obstacles
            ]
        }
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
    
    def is_valid_position(self, x: int, y: int, time: int = 0) -> bool:
        """Check if position is valid and not blocked"""
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        
        if (x, y) in self.obstacles:
            return False
        
        for mo in self.moving_obstacles:
            if mo.get_position(time) == (x, y):
                return False
        
        return True
    
    def get_cost(self, x: int, y: int) -> int:
        """Get terrain cost for position"""
        if not self.is_valid_position(x, y):
            return float('inf')
        return self.grid[y][x]
    
    def get_neighbors(self, state: State) -> List[Tuple[State, int]]:
        """Get valid neighboring states with costs"""
        neighbors = []
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]  
        
        for dx, dy in directions:
            new_x, new_y = state.x + dx, state.y + dy
            new_time = state.time + 1
            
            if self.is_valid_position(new_x, new_y, new_time):
                cost = self.get_cost(new_x, new_y)
                new_state = State(new_x, new_y, new_time)
                neighbors.append((new_state, cost))
        
        return neighbors
    
    def manhattan_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """Calculate Manhattan distance between two positions"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def euclidean_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> float:
        """Calculate Euclidean distance between two positions"""
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    def _build_obstacle_mask(self) -> List[List[int]]:
        mask = [[0 for _ in range(self.width)] for _ in range(self.height)]
        for (x, y) in self.obstacles:
            if 0 <= x < self.width and 0 <= y < self.height:
                mask[y][x] = 1
        return mask

    def visualize(self, path: Optional[List[State]] = None, time_step: int = 0, save_path: Optional[str] = None, title: Optional[str] = None):
        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError("matplotlib is not installed. Please install requirements and retry.")
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_aspect('equal')
        ax.set_title(title or "GridWorld")
        im = ax.imshow(self.grid, cmap='YlGnBu', origin='upper')
        obstacle_mask = self._build_obstacle_mask()
        ax.imshow(obstacle_mask, cmap='gray', alpha=0.7, origin='upper')
        for mo in self.moving_obstacles:
            mx, my = mo.get_position(time_step)
            if 0 <= mx < self.width and 0 <= my < self.height:
                ax.scatter([mx], [my], c='red', s=80, marker='s', label='Moving Obstacle')
        if self.start:
            ax.scatter([self.start[0]], [self.start[1]], c='lime', s=100, marker='o', label='Start')
        if self.goal:
            ax.scatter([self.goal[0]], [self.goal[1]], c='gold', s=100, marker='*', label='Goal')
        if path:
            xs = [s.x for s in path]
            ys = [s.y for s in path]
            ax.plot(xs, ys, color='crimson', linewidth=2, label='Path')
        ax.set_xlim(-0.5, self.width - 0.5)
        ax.set_ylim(self.height - 0.5, -0.5)
        ax.grid(True, which='both', color='lightgray', linewidth=0.5)
        ax.set_xticks(range(self.width))
        ax.set_yticks(range(self.height))
        ax.legend(loc='upper right', fontsize=8)
        fig.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
            fig.savefig(save_path, dpi=150)
            plt.close(fig)
        else:
            plt.show()

    def animate_dynamic(self, path: List[State], save_path: Optional[str] = None, interval_ms: int = 300, title: Optional[str] = None):
        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError("matplotlib is not installed. Please install requirements and retry.")
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_aspect('equal')
        ax.set_title(title or "Dynamic Execution")
        ax.set_xlim(-0.5, self.width - 0.5)
        ax.set_ylim(self.height - 0.5, -0.5)
        ax.grid(True, which='both', color='lightgray', linewidth=0.5)
        ax.set_xticks(range(self.width))
        ax.set_yticks(range(self.height))
        ax.imshow(self.grid, cmap='YlGnBu', origin='upper')
        ax.imshow(self._build_obstacle_mask(), cmap='gray', alpha=0.7, origin='upper')
        if self.start:
            ax.scatter([self.start[0]], [self.start[1]], c='lime', s=100, marker='o')
        if self.goal:
            ax.scatter([self.goal[0]], [self.goal[1]], c='gold', s=100, marker='*')
        path_line, = ax.plot([], [], color='crimson', linewidth=2)
        moving_scatter = ax.scatter([], [], c='red', s=80, marker='s')

        def init():
            path_line.set_data([], [])
            moving_scatter.set_offsets([])
            return path_line, moving_scatter

        def update(frame: int):
            max_idx = min(frame, len(path) - 1)
            xs = [s.x for s in path[:max_idx+1]]
            ys = [s.y for s in path[:max_idx+1]]
            path_line.set_data(xs, ys)
            moves = []
            for mo in self.moving_obstacles:
                mx, my = mo.get_position(frame)
                moves.append([mx, my])
            if moves:
                moving_scatter.set_offsets(moves)
            return path_line, moving_scatter

        ani = animation.FuncAnimation(fig, update, init_func=init, frames=max(1, len(path)), interval=interval_ms, blit=True)
        fig.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
            ext = os.path.splitext(save_path)[1].lower()
            if ext == '.gif':
                try:
                    ani.save(save_path, writer='pillow')
                except Exception:
                    ani.save(save_path.replace('.gif', '.mp4'), writer='ffmpeg')
            else:
                ani.save(save_path, writer='ffmpeg')
            plt.close(fig)
        else:
            plt.show()

class SearchResult:
    def __init__(self, path: List[State] = None, cost: int = 0, 
                 nodes_expanded: int = 0, time_taken: float = 0.0, 
                 algorithm: str = ""):
        self.path = path or []
        self.cost = cost
        self.nodes_expanded = nodes_expanded
        self.time_taken = time_taken
        self.algorithm = algorithm
        self.success = path is not None and len(path) > 0

class PathPlanner:
    def __init__(self, grid_world: GridWorld):
        self.grid_world = grid_world
    
    def bfs(self, start: State, goal: Tuple[int, int]) -> SearchResult:
        """Breadth-First Search implementation"""
        start_time = time.time()
        queue = deque([(start, [start], 0)])
        visited = {start}
        nodes_expanded = 0
        
        while queue:
            current_state, path, cost = queue.popleft()
            nodes_expanded += 1
            
            if (current_state.x, current_state.y) == goal:
                return SearchResult(
                    path=path,
                    cost=cost,
                    nodes_expanded=nodes_expanded,
                    time_taken=time.time() - start_time,
                    algorithm="BFS"
                )
            
            for next_state, move_cost in self.grid_world.get_neighbors(current_state):
                if next_state not in visited:
                    visited.add(next_state)
                    new_path = path + [next_state]
                    new_cost = cost + move_cost
                    queue.append((next_state, new_path, new_cost))
        
        return SearchResult(
            nodes_expanded=nodes_expanded,
            time_taken=time.time() - start_time,
            algorithm="BFS"
        )
    
    def uniform_cost_search(self, start: State, goal: Tuple[int, int]) -> SearchResult:
        """Uniform Cost Search (Dijkstra) implementation"""
        start_time = time.time()
        heap = [(0, 0, start, [start])]  
        visited = set()
        tie_breaker = 1
        nodes_expanded = 0
        
        while heap:
            cost, _, current_state, path = heapq.heappop(heap)
            
            if current_state in visited:
                continue
                
            visited.add(current_state)
            nodes_expanded += 1
            
            if (current_state.x, current_state.y) == goal:
                return SearchResult(
                    path=path,
                    cost=cost,
                    nodes_expanded=nodes_expanded,
                    time_taken=time.time() - start_time,
                    algorithm="UCS"
                )
            
            for next_state, move_cost in self.grid_world.get_neighbors(current_state):
                if next_state not in visited:
                    new_cost = cost + move_cost
                    new_path = path + [next_state]
                    heapq.heappush(heap, (new_cost, tie_breaker, next_state, new_path))
                    tie_breaker += 1
        
        return SearchResult(
            nodes_expanded=nodes_expanded,
            time_taken=time.time() - start_time,
            algorithm="UCS"
        )
    
    def a_star(self, start: State, goal: Tuple[int, int], 
              heuristic: str = "manhattan") -> SearchResult:
        """A* Search implementation with admissible heuristic"""
        start_time = time.time()
        
        def get_heuristic(state: State) -> float:
            pos = (state.x, state.y)
            if heuristic == "manhattan":
                return self.grid_world.manhattan_distance(pos, goal)
            elif heuristic == "euclidean":
                return self.grid_world.euclidean_distance(pos, goal)
            else:
                return 0
        
        heap = [(get_heuristic(start), 0, 0, start, [start])]  # (f_score, g_score, tie_breaker, state, path)
        visited = {}
        tie_breaker = 1
        nodes_expanded = 0
        
        while heap:
            f_score, g_score, _, current_state, path = heapq.heappop(heap)
            
            if current_state in visited and visited[current_state] <= g_score:
                continue
                
            visited[current_state] = g_score
            nodes_expanded += 1
            
            if (current_state.x, current_state.y) == goal:
                return SearchResult(
                    path=path,
                    cost=g_score,
                    nodes_expanded=nodes_expanded,
                    time_taken=time.time() - start_time,
                    algorithm=f"A*({heuristic})"
                )
            
            for next_state, move_cost in self.grid_world.get_neighbors(current_state):
                new_g_score = g_score + move_cost
                
                if next_state not in visited or visited[next_state] > new_g_score:
                    new_f_score = new_g_score + get_heuristic(next_state)
                    new_path = path + [next_state]
                    heapq.heappush(heap, (new_f_score, new_g_score, tie_breaker, next_state, new_path))
                    tie_breaker += 1
        
        return SearchResult(
            nodes_expanded=nodes_expanded,
            time_taken=time.time() - start_time,
            algorithm=f"A*({heuristic})"
        )

class LocalSearchPlanner:
    def __init__(self, grid_world: GridWorld):
        self.grid_world = grid_world
    
    def hill_climbing(self, start: State, goal: Tuple[int, int], 
                     max_restarts: int = 10) -> SearchResult:
        """Hill climbing with random restarts"""
        start_time = time.time()
        best_solution = None
        best_cost = float('inf')
        total_nodes = 0
        
        for restart in range(max_restarts):
            current_path, cost, nodes = self._single_hill_climb(start, goal)
            total_nodes += nodes
            
            if current_path and cost < best_cost:
                best_solution = current_path
                best_cost = cost
        
        return SearchResult(
            path=best_solution,
            cost=best_cost if best_solution else 0,
            nodes_expanded=total_nodes,
            time_taken=time.time() - start_time,
            algorithm="Hill Climbing"
        )
    
    def _single_hill_climb(self, start: State, goal: Tuple[int, int]) -> Tuple[List[State], int, int]:
        """Single hill climbing attempt"""
        current = start
        path = [current]
        cost = 0
        nodes_expanded = 0
        max_steps = 1000
        
        for _ in range(max_steps):
            nodes_expanded += 1
            
            if (current.x, current.y) == goal:
                return path, cost, nodes_expanded
            
            neighbors = self.grid_world.get_neighbors(current)
            if not neighbors:
                break
            
            best_neighbor = None
            best_value = float('inf')
            
            for next_state, move_cost in neighbors:
                distance = self.grid_world.manhattan_distance((next_state.x, next_state.y), goal)
                if distance < best_value:
                    best_value = distance
                    best_neighbor = (next_state, move_cost)
            
            if best_neighbor is None:
                break
            
            next_state, move_cost = best_neighbor
            current_distance = self.grid_world.manhattan_distance((current.x, current.y), goal)
            
            if best_value >= current_distance:
                break
            
            current = next_state
            path.append(current)
            cost += move_cost
        
        return None, 0, nodes_expanded
    
    def simulated_annealing(self, start: State, goal: Tuple[int, int]) -> SearchResult:
        """Simulated Annealing implementation"""
        start_time = time.time()
        
        def energy(state: State) -> float:
            return self.grid_world.manhattan_distance((state.x, state.y), goal)
        
        def temperature(t: int) -> float:
            return max(0.01, 100 * (0.95 ** t))
        
        current = start
        current_energy = energy(current)
        path = [current]
        cost = 0
        nodes_expanded = 0
        
        for t in range(1000):
            nodes_expanded += 1
            temp = temperature(t)
            
            if current_energy == 0: 
                break
            
            neighbors = self.grid_world.get_neighbors(current)
            if not neighbors:
                break
            
            next_state, move_cost = random.choice(neighbors)
            next_energy = energy(next_state)
            
            delta_energy = next_energy - current_energy
            if delta_energy < 0 or random.random() < math.exp(-delta_energy / temp):
                current = next_state
                current_energy = next_energy
                path.append(current)
                cost += move_cost
        
        success = current_energy == 0
        return SearchResult(
            path=path if success else None,
            cost=cost if success else 0,
            nodes_expanded=nodes_expanded,
            time_taken=time.time() - start_time,
            algorithm="Simulated Annealing"
        )

class DynamicReplanner:
    def __init__(self, grid_world: GridWorld, planner: PathPlanner):
        self.grid_world = grid_world
        self.planner = planner
        self.current_path = []
        self.current_position = 0
    
    def execute_with_replanning(self, algorithm: str = "a_star") -> Dict:
        """Execute path with dynamic replanning when obstacles appear"""
        if not self.grid_world.start or not self.grid_world.goal:
            return {"success": False, "error": "Start or goal not set"}
        
        logs = []
        total_cost = 0
        total_replans = 0
        
        current_state = State(*self.grid_world.start, 0)
        
        result = self._plan_path(current_state, algorithm)
        if not result.success:
            return {"success": False, "error": "Initial planning failed"}
        
        self.current_path = result.path
        logs.append(f"Initial plan: {len(self.current_path)} steps, cost: {result.cost}")
        
        for step in range(len(self.current_path)):
            current_state = self.current_path[step]
            
            if self._path_blocked(step):
                logs.append(f"Step {step}: Obstacle detected, replanning...")
                total_replans += 1
                
                replan_result = self._plan_path(current_state, algorithm)
                if replan_result.success:
                    self.current_path = self.current_path[:step+1] + replan_result.path[1:]
                    logs.append(f"Replanned: {len(replan_result.path)} steps, cost: {replan_result.cost}")
                else:
                    logs.append("Replanning failed!")
                    return {
                        "success": False, 
                        "logs": logs, 
                        "total_replans": total_replans
                    }
            
            if step < len(self.current_path) - 1:
                next_state = self.current_path[step + 1]
                step_cost = self.grid_world.get_cost(next_state.x, next_state.y)
                total_cost += step_cost
                logs.append(f"Step {step}: Move to ({next_state.x}, {next_state.y}), cost: {step_cost}")
        
        return {
            "success": True,
            "logs": logs,
            "total_cost": total_cost,
            "total_replans": total_replans,
            "final_path": self.current_path
        }
    
    def _plan_path(self, start: State, algorithm: str) -> SearchResult:
        """Plan path using specified algorithm"""
        if algorithm == "bfs":
            return self.planner.bfs(start, self.grid_world.goal)
        elif algorithm == "ucs":
            return self.planner.uniform_cost_search(start, self.grid_world.goal)
        elif algorithm == "a_star":
            return self.planner.a_star(start, self.grid_world.goal)
        else:
            return SearchResult()
    
    def _path_blocked(self, current_step: int) -> bool:
        """Check if current path is blocked (simulate dynamic obstacle detection)"""
        return random.random() < 0.1 and current_step > 5

def create_test_maps():
    """Create test maps for evaluation"""
    
    small_map = GridWorld(10, 10)
    small_map.start = (1, 1)
    small_map.goal = (8, 8)
    small_map.obstacles = {(3, 3), (4, 4), (5, 5), (6, 3), (3, 6)}
    small_map.save_to_file("small_map.json")
    
    medium_map = GridWorld(20, 20)
    medium_map.start = (2, 2)
    medium_map.goal = (17, 17)
    for y in range(20):
        for x in range(20):
            if (x + y) % 3 == 0:
                medium_map.grid[y][x] = 2  
            elif (x + y) % 5 == 0:
                medium_map.grid[y][x] = 3  
    
    medium_map.obstacles = {(5, 5), (6, 5), (7, 5), (10, 10), (11, 10), 
                           (12, 10), (15, 7), (15, 8), (15, 9)}
    medium_map.save_to_file("medium_map.json")
    
    large_map = GridWorld(30, 30)
    large_map.start = (2, 2)
    large_map.goal = (27, 27)
    
    for y in range(30):
        for x in range(30):
            if (x + y) % 4 == 0:
                large_map.grid[y][x] = 2
            elif (x + y) % 7 == 0:
                large_map.grid[y][x] = 4
    
    for i in range(5, 25, 5):
        for j in range(5, 25, 5):
            large_map.obstacles.add((i, j))
            large_map.obstacles.add((i+1, j))
            large_map.obstacles.add((i, j+1))
    
    large_map.save_to_file("large_map.json")
    
    dynamic_map = GridWorld(15, 15)
    dynamic_map.start = (1, 1)
    dynamic_map.goal = (13, 13)
    dynamic_map.obstacles = {(5, 5), (6, 6), (7, 7)}
    
    moving_obstacle1 = MovingObstacle(
        positions=[(8, 8), (8, 9), (9, 9), (9, 8)],
        period=4
    )
    moving_obstacle2 = MovingObstacle(
        positions=[(3, 10), (4, 10), (5, 10), (4, 10)],
        period=4
    )
    
    dynamic_map.moving_obstacles = [moving_obstacle1, moving_obstacle2]
    dynamic_map.save_to_file("dynamic_map.json")
    
    print("Created test maps: small_map.json, medium_map.json, large_map.json, dynamic_map.json")

def run_experiments():
    """Run comprehensive experiments on all test maps"""
    maps = ["small_map.json", "medium_map.json", "large_map.json", "dynamic_map.json"]
    algorithms = ["bfs", "ucs", "a_star_manhattan", "a_star_euclidean", "hill_climbing", "simulated_annealing"]
    
    results = {}
    
    for map_file in maps:
        print(f"\n=== Testing {map_file} ===")
        grid_world = GridWorld(10, 10)
        
        try:
            grid_world.load_from_file(map_file)
        except FileNotFoundError:
            print(f"Map file {map_file} not found. Creating test maps...")
            create_test_maps()
            grid_world.load_from_file(map_file)
        
        planner = PathPlanner(grid_world)
        local_planner = LocalSearchPlanner(grid_world)
        
        map_results = {}
        
        for algorithm in algorithms:
            print(f"  Running {algorithm}...")
            
            start_state = State(*grid_world.start, 0)
            
            if algorithm == "bfs":
                result = planner.bfs(start_state, grid_world.goal)
            elif algorithm == "ucs":
                result = planner.uniform_cost_search(start_state, grid_world.goal)
            elif algorithm == "a_star_manhattan":
                result = planner.a_star(start_state, grid_world.goal, "manhattan")
            elif algorithm == "a_star_euclidean":
                result = planner.a_star(start_state, grid_world.goal, "euclidean")
            elif algorithm == "hill_climbing":
                result = local_planner.hill_climbing(start_state, grid_world.goal)
            elif algorithm == "simulated_annealing":
                result = local_planner.simulated_annealing(start_state, grid_world.goal)
            
            map_results[algorithm] = {
                "success": result.success,
                "cost": result.cost,
                "nodes_expanded": result.nodes_expanded,
                "time_taken": result.time_taken,
                "path_length": len(result.path) if result.path else 0
            }
            
            if result.success:
                print(f"    Success! Cost: {result.cost}, Nodes: {result.nodes_expanded}, Time: {result.time_taken:.4f}s")
            else:
                print(f"    Failed! Nodes: {result.nodes_expanded}, Time: {result.time_taken:.4f}s")
        
        results[map_file] = map_results
        
        if map_file == "dynamic_map.json":
            print("  Testing dynamic replanning...")
            replanner = DynamicReplanner(grid_world, planner)
            replan_result = replanner.execute_with_replanning("a_star")
            print(f"    Dynamic replanning: Success={replan_result['success']}, Replans={replan_result.get('total_replans', 0)}")
    
    print("\n" + "="*80)
    print("EXPERIMENTAL RESULTS SUMMARY")
    print("="*80)
    print(f"{'Map':<15} {'Algorithm':<20} {'Success':<8} {'Cost':<8} {'Nodes':<8} {'Time(s)':<10}")
    print("-"*80)
    
    for map_file, map_results in results.items():
        for algorithm, result in map_results.items():
            print(f"{map_file:<15} {algorithm:<20} {str(result['success']):<8} "
                  f"{result['cost']:<8} {result['nodes_expanded']:<8} {result['time_taken']:<10.4f}")
    
    return results

def main():
    """Main function with CLI interface"""
    parser = argparse.ArgumentParser(description="Autonomous Delivery Agent")
    parser.add_argument("--create-maps", action="store_true", help="Create test maps")
    parser.add_argument("--run-experiments", action="store_true", help="Run all experiments")
    parser.add_argument("--map", type=str, help="Map file to load")
    parser.add_argument("--algorithm", type=str, default="a_star", 
                       choices=["bfs", "ucs", "a_star", "hill_climbing", "simulated_annealing"],
                       help="Algorithm to use")
    parser.add_argument("--heuristic", type=str, default="manhattan",
                       choices=["manhattan", "euclidean"],
                       help="Heuristic for A*")
    parser.add_argument("--dynamic", action="store_true", help="Test dynamic replanning")
    parser.add_argument("--visualize-map", action="store_true", help="Render the map")
    parser.add_argument("--visualize-path", action="store_true", help="Render the map with path overlay")
    parser.add_argument("--animate-dynamic", action="store_true", help="Animate dynamic execution if dynamic map")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory to save figures/animations/results")
    parser.add_argument("--export-csv", type=str, default=None, help="Path to export experiment results as CSV")
    parser.add_argument("--plot-results", action="store_true", help="After experiments, save summary plots to output dir")
    
    args = parser.parse_args()
    
    if args.create_maps:
        create_test_maps()
        return
    
    if args.run_experiments:
        results = run_experiments()
        if args.export_csv:
            os.makedirs(os.path.dirname(args.export_csv), exist_ok=True) if os.path.dirname(args.export_csv) else None
            with open(args.export_csv, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["map", "algorithm", "success", "cost", "nodes_expanded", "time_taken", "path_length"])
                for map_file, map_results in results.items():
                    for alg, res in map_results.items():
                        writer.writerow([
                            map_file,
                            alg,
                            res["success"],
                            res["cost"],
                            res["nodes_expanded"],
                            format(res["time_taken"], ".6f"),
                            res["path_length"],
                        ])
        if args.plot_results:
            if not MATPLOTLIB_AVAILABLE:
                print("matplotlib not available; skipping plots.")
            else:
                out_dir = args.output_dir
                os.makedirs(out_dir, exist_ok=True)
                for map_file, map_results in results.items():
                    algs = list(map_results.keys())
                    costs = [map_results[a]["cost"] for a in algs]
                    nodes = [map_results[a]["nodes_expanded"] for a in algs]
                    times = [map_results[a]["time_taken"] for a in algs]
                    plt.figure(figsize=(8,4))
                    plt.title(f"Costs - {map_file}")
                    plt.bar(algs, costs, color='steelblue')
                    plt.ylabel("Path cost")
                    plt.xticks(rotation=30, ha='right')
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"costs_{os.path.splitext(map_file)[0]}.png"), dpi=150)
                    plt.close()
                    plt.figure(figsize=(8,4))
                    plt.title(f"Nodes Expanded - {map_file}")
                    plt.bar(algs, nodes, color='indianred')
                    plt.ylabel("Nodes expanded")
                    plt.xticks(rotation=30, ha='right')
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"nodes_{os.path.splitext(map_file)[0]}.png"), dpi=150)
                    plt.close()
                    plt.figure(figsize=(8,4))
                    plt.title(f"Runtime (s) - {map_file}")
                    plt.bar(algs, times, color='darkseagreen')
                    plt.ylabel("Time (s)")
                    plt.xticks(rotation=30, ha='right')
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"runtime_{os.path.splitext(map_file)[0]}.png"), dpi=150)
                    plt.close()
        return
    
    if args.map:
        grid_world = GridWorld(10, 10)
        grid_world.load_from_file(args.map)
        
        planner = PathPlanner(grid_world)
        local_planner = LocalSearchPlanner(grid_world)
        
        start_state = State(*grid_world.start, 0)
        
        print(f"Solving {args.map} with {args.algorithm}")
        
        if args.dynamic:
            replanner = DynamicReplanner(grid_world, planner)
            result = replanner.execute_with_replanning(args.algorithm)
            print("Dynamic Replanning Results:")
            for log in result["logs"]:
                print(f"  {log}")
            if args.animate_dynamic and result.get("final_path"):
                out_dir = args.output_dir
                os.makedirs(out_dir, exist_ok=True)
                anim_path = os.path.join(out_dir, "dynamic_animation.mp4")
                grid_world.animate_dynamic(result["final_path"], save_path=anim_path, interval_ms=300, title="Dynamic Replanning")
                print(f"Saved animation to {anim_path}")
        else:
            if args.algorithm == "bfs":
                result = planner.bfs(start_state, grid_world.goal)
            elif args.algorithm == "ucs":
                result = planner.uniform_cost_search(start_state, grid_world.goal)
            elif args.algorithm == "a_star":
                result = planner.a_star(start_state, grid_world.goal, args.heuristic)
            elif args.algorithm == "hill_climbing":
                result = local_planner.hill_climbing(start_state, grid_world.goal)
            elif args.algorithm == "simulated_annealing":
                result = local_planner.simulated_annealing(start_state, grid_world.goal)
            
            print(f"Result: Success={result.success}, Cost={result.cost}, "
                  f"Nodes={result.nodes_expanded}, Time={result.time_taken:.4f}s")
            
            if result.success:
                print("Path:", [(s.x, s.y) for s in result.path])
                if args.visualize_map or args.visualize_path:
                    out_dir = args.output_dir
                    os.makedirs(out_dir, exist_ok=True)
                    ts = int(time.time())
                    if args.visualize_map and not args.visualize_path:
                        save_path = os.path.join(out_dir, f"map_{ts}.png")
                        grid_world.visualize(path=None, time_step=0, save_path=save_path, title=f"Map: {os.path.basename(args.map)}")
                        print(f"Saved map visualization to {save_path}")
                    else:
                        save_path = os.path.join(out_dir, f"path_{args.algorithm}_{ts}.png")
                        grid_world.visualize(path=result.path, time_step=0, save_path=save_path, title=f"{args.algorithm} Path")
                        print(f"Saved path visualization to {save_path}")
    else:
        print("Use --help for usage information")
        print("Quick start:")
        print("  python delivery_agent.py --create-maps")
        print("  python delivery_agent.py --run-experiments")

if __name__ == "__main__":
    main()
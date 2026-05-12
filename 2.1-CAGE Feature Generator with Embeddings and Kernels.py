!pip install grakel --force-reinstall
!pip install "numpy<2.0,>=1.26" --force-reinstall
!pip install scipy==1.9.3 --force-reinstall

import os
import re
import networkx as nx
import pandas as pd
from datetime import datetime
from functools import lru_cache
import difflib
import sqlite3
from collections import defaultdict
import time
import json
import traceback
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from grakel.kernels import (
    VertexHistogram,
    EdgeHistogram,
    WeisfeilerLehman,
    WeisfeilerLehmanOptimalAssignment,
    NeighborhoodHash,
    Propagation,
    ShortestPath,
    GraphletSampling,
    PyramidMatch,
)
from grakel import Graph as GrakelGraph
import warnings

warnings.filterwarnings("ignore")

REF_RX = re.compile(r'^RefCode(\d*)_segment_(\d+)\.txt$', re.IGNORECASE)
STUDENT_REF_HINT_RX = re.compile(r'refcode\s*(\d+)', re.IGNORECASE)

KEYWORDS = {
    "Java": ["IF", "ELSE", "ELSE_IF", "WHILE", "DO_WHILE", "FOR", "SWITCH", "CASE", "DEFAULT", "TRY", "CATCH", "FINALLY", "CLOSE", "STATEMENT"],
    "C++": ["if", "else", "while", "do", "for", "switch", "case", "default", "try", "catch", "finally", "break", "continue", "return", "goto", "CLOSE", "STATEMENT"]
}
CONTROL_KEYWORDS = {
    "Java": ["IF", "ELSE IF", "WHILE", "DO", "FOR", "SWITCH", "CASE", "DEFAULT",],
    "C++": ["if", "else", "while", "do", "for", "switch", "case", "default"]
}

model = SentenceTransformer('all-MiniLM-L6-v2')

GRAPH_KERNELS = {
    "VertexHistogram": lambda: VertexHistogram(),
    "EdgeHistogram": lambda: EdgeHistogram(),
    "WeisfeilerLehman": lambda: WeisfeilerLehman(n_iter=3, base_graph_kernel=VertexHistogram()),
    "WeisfeilerLehmanOA": lambda: WeisfeilerLehmanOptimalAssignment(n_iter=3),
    "NeighborhoodHash": lambda: NeighborhoodHash(),
    "Propagation": lambda: Propagation(),
    "ShortestPath": lambda: ShortestPath(normalize=True),
    "GraphletSampling": lambda: GraphletSampling(normalize=True, sampling={'n_samples': 100, 'seed': 42}),
    "PyramidMatch": lambda: PyramidMatch(normalize=True)
}

# --- Graph parser ---
def parse_text_graph(text):
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if any("Control Flow Graph" in line for line in lines):
        graph_type = "CFG"
    elif any("Data Dependency Graph" in line for line in lines):
        graph_type = "DDG"
    else:
        graph_type = "AST"

    if graph_type == "AST":
        labels = {}
        edges = []
        stack = []
        label_count = defaultdict(int)
        node_id = 0
        for line in lines:
            indent = len(line) - len(line.lstrip(' '))
            label = line.strip()
            label_count[label] += 1
            norm_label = f"{label}_{label_count[label]}"
            labels[node_id] = norm_label
            while stack and stack[-1][0] >= indent:
                stack.pop()
            if stack:
                parent_id = stack[-1][1]
                edges.append((parent_id, node_id))
            stack.append((indent, node_id))
            node_id += 1
        return edges, labels

    elif graph_type == "CFG":
        labels = {}
        edges = []
        prev_id = None
        for line in lines:
            m = re.match(r"(\d+)", line)
            if not m:
                continue
            node_id = int(m.group(1))
            labels[node_id] = line
            if prev_id is not None:
                edges.append((prev_id, node_id))
            prev_id = node_id
        return edges, labels

    elif graph_type == "DDG":
        nodes = {}
        edges = []
        for line in lines:
            if line.startswith("Data Dependency Graph"):
                continue
            m_node = re.match(r"(DDG_\d+)\s*\[(\d+)\]", line)
            if m_node:
                nodes[m_node.group(1)] = int(m_node.group(2))
                continue
            m_edge = re.match(r"(DDG_\d+)\s*-->\s*(DDG_\d+)", line)
            if m_edge:
                edges.append((m_edge.group(1), m_edge.group(2)))
        edges_idx = []
        for src, dst in edges:
            if src in nodes and dst in nodes:
                edges_idx.append((nodes[src], nodes[dst]))
        labels = {idx: lbl for lbl, idx in nodes.items()}
        return edges_idx, labels

    else:
        return [], {}

def extract_details_from_filename(filename):
    parts = filename.split('_')
    student_id = parts[0]
    segment_id = '_'.join(parts[1:]).replace('.txt', '')
    return student_id, segment_id

def remove_comments_and_javadoc(code, pl):
    """Removes comments and Javadoc from the code string."""
    if pl == "Java":
        cleaned_code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
        cleaned_code = re.sub(r"//.*", "", cleaned_code)
    elif pl == "C++":
        cleaned_code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
        cleaned_code = re.sub(r"//.*", "", cleaned_code)
        cleaned_code = re.sub(r"///.*", "", cleaned_code)
        cleaned_code = re.sub(r"//!.*", "", cleaned_code)
    else:
        cleaned_code = code
    return cleaned_code

def calculate_eloc(code, pl):
    lines = code.split("\n")
    count = 0
    in_multiline_comment = False
    in_javadoc = False
    in_doxygen = False

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if pl == "Java":
            if line.startswith("/*"):
                in_multiline_comment = True
            if line.startswith("/**"):
                in_javadoc = True
            if line.endswith("*/"):
                in_multiline_comment = False
                in_javadoc = False
                continue

            if in_multiline_comment or line.startswith("*") or in_javadoc or line.startswith("//"):
                continue

            if line.startswith("//"):
                continue

            count += 1

            if line.count(";") > 1:
                count += (line.count(";") - 1)
        elif pl == "C++":
            if line.startswith("/*"):
                in_multiline_comment = True
                if line.startswith("/**") or line.startswith("/*!"):
                    in_doxygen = True
            if line.endswith("*/"):
                in_multiline_comment = False
                in_doxygen = False
                continue

            if in_multiline_comment or line.startswith("*") or in_doxygen or line.startswith("//"):
                continue

            if line.startswith("//") or line.startswith("///") or line.startswith("//!"):
                continue

            count += 1

            if line.count(";") > 1:
                count += (line.count(";") - 1)

    return count

def calculate_lloc(code, pl):
    code = remove_comments_and_javadoc(code, pl)
    if pl == "Java":
        return len(re.findall(r'\b(if|else|else if|for|do|while|switch|case|default)\b', code))
    elif pl == "C++":
          return len(re.findall(r'\b(if|else|while|do|for|switch|case|default)\b', code))
    else:
        return 0


def calculate_cyclomatic_complexity(code, pl):
    code = remove_comments_and_javadoc(code, pl)
    if pl == "Java":
        control_structures = len(re.findall(r'\b(if|else|else if|for|do|while|switch|case|default)\b', code))
    elif pl == "C++":
        control_structures = len(re.findall(r'\b(if|else|while|do|for|switch|case|default)\b', code))
    else:
        control_structures = 0
    logical_operators = len(re.findall(r'(\|\|)|(&&)|(\|)|(&)', code))
    return 1 + control_structures + logical_operators

def calculate_operands_operators(code, pl):
    code = remove_comments_and_javadoc(code, pl)
    operators = re.findall(r'(\+\+|--|==|!=|<=|>=|\|\||&&|[-+*/%=<>&|!])', code)
    return len(operators)

class ASTNode:
    def __init__(self, value, children=None):
        self.value = value
        self.children = children if children else []

    def add_child(self, child):
        self.children.append(child)

    def __repr__(self):
        return self.value

class ASTBuilder:
    def __init__(self, code_lines, pl):
        self.root = None
        self.code_lines = code_lines
        self.pl = pl
        self.remove_comments()
        self.line_types = []
        self.control_keywords = KEYWORDS[self.pl]

    def remove_comments(self):
        cleaned_lines = []
        in_multiline_comment = False

        for line in self.code_lines:
            stripped = line.strip()

            if "/*" in stripped:
                in_multiline_comment = True
                line = re.sub(r"/\*.*?\*/", "", line).strip()
                if "*/" in line:
                    in_multiline_comment = False
                else:
                    continue

            if in_multiline_comment:
                if "*/" in stripped:
                    in_multiline_comment = False
                continue

            line = re.sub(r"//.*", "", line).rstrip()

            if line:
                cleaned_lines.append(line)

        self.code_lines = cleaned_lines


    def determine_line_type(self, line):
        line = line.strip().lower()

        if self.pl == "Java":
            if "if" in line and "else" in line:
                return "ELSE_IF"
            elif "if" in line:
                return "IF"
            elif "else" in line:
                return "ELSE"
            elif "while" in line:
                return "WHILE"
            elif "do " in line:
                return "DO_WHILE"
            elif "for" in line:
                return "FOR"
            elif "switch" in line:
                return "SWITCH"
            elif "case" in line:
                return "CASE"
            elif "default" in line:
                return "DEFAULT"
            elif "try" in line:
                return "TRY"
            elif "catch" in line:
                return "CATCH"
            elif "finally" in line:
                return "FINALLY"
            elif "}" in line:
                return "CLOSE"
            elif "return" in line:
                return "RETURN"
            elif re.match(r'\b[a-zA-Z_$][\w$]*\s*=\s*', line):
                return "ASSIGNMENT"
            elif re.match(r'.+;.+', line) and not any(keyword.lower() in line for keyword in self.control_keywords):
                return "EXPRESSION"
            else:
                return "STATEMENT"
        elif self.pl == "C++":
            if "if" in line:
                return "IF"
            elif "else" in line:
                return "ELSE"
            elif "while" in line:
                return "WHILE"
            elif "do" in line:
                return "DO_WHILE"
            elif "for" in line:
                return "FOR"
            elif "switch" in line:
                return "SWITCH"
            elif "case" in line:
                return "CASE"
            elif "default" in line:
                return "DEFAULT"
            elif "try" in line:
                return "TRY"
            elif "catch" in line:
                return "CATCH"
            elif "finally" in line:
                return "FINALLY"
            elif "}" in line:
                return "CLOSE"
            elif "return" in line:
                return "RETURN"
            elif "break" in line:
                return "BREAK"
            elif "continue" in line:
                return "CONTINUE"
            elif "goto" in line:
                return "GOTO"
            elif re.match(r'\b[a-zA-Z_][\w]*\s*=\s*', line):
                return "ASSIGNMENT"
            elif re.match(r'.+;.+', line) and not any(keyword.lower() in line for keyword in self.control_keywords):
                return "EXPRESSION"
            else:
                return "STATEMENT"
        else:
            return "UNKNOWN"


    def annotate_line_types(self):
        for line in self.code_lines:
            line_type = self.determine_line_type(line)
            self.line_types.append((line.strip(), line_type))

    def build_ast(self):
        self.annotate_line_types()
        self.root = ASTNode("AST")
        parent_stack = [self.root]

        for line, line_type in self.line_types:
            if line_type in {"WHILE", "DO_WHILE", "IF", "ELSE_IF", "FOR", "SWITCH", "TRY", "CATCH", "FINALLY"}:
                new_node = ASTNode(f"{line_type}")
                parent_stack[-1].add_child(new_node)
                parent_stack.append(new_node)

            elif line_type in {"ELSE"}:
                new_node = ASTNode(f"ELSE")
                if parent_stack and parent_stack[-1].value.startswith("IF"):
                    parent_stack[-1].add_child(new_node)
                else:
                    parent_stack[-2].add_child(new_node)
                parent_stack.append(new_node)
            elif line_type in {"CASE", "DEFAULT"}:
                new_node = ASTNode(f"CASE")
                if parent_stack and parent_stack[-1].value.startswith("SWITCH"):
                    parent_stack[-1].add_child(new_node)
                else:
                    parent_stack[-2].add_child(new_node)
                parent_stack.append(new_node)
            elif line_type == "CLOSE":
                if len(parent_stack) > 1:
                    parent_stack.pop()
            elif line_type in {"ASSIGNMENT", "EXPRESSION", "RETURN", "BREAK", "CONTINUE", "GOTO"}:
                new_node = ASTNode(f"{line_type}")
                parent_stack[-1].add_child(new_node)
            else:
                statement_node = ASTNode(f"STATEMENT")
                parent_stack[-1].add_child(statement_node)


        return self.root

    def calculate_depth(self, node=None):
        if node is None:
            node = self.root
        if not node.children:
            return 1
        return 1 + max(self.calculate_depth(child) for child in node.children)

    def calculate_width(self, node=None):
        if node is None:
            node = self.root

        level_widths = []

        def traverse_level(node, depth=0):
            if len(level_widths) <= depth:
                level_widths.append(0)
            level_widths[depth] += 1
            for child in node.children:
                traverse_level(child, depth + 1)

        traverse_level(node)
        return max(level_widths)

    def count_nodes(self, node=None):
        if node is None:
            node = self.root
        return 1 + sum(self.count_nodes(child) for child in node.children)

    def count_edges(self, node=None):
        if node is None:
            node = self.root
        return sum(len(child.children) for child in node.children) + len(node.children)


    def ast_to_text(self, node=None, indent=0):
        if node is None:
            node = self.root

        text = " " * indent + str(node) + "\n"
        for child in node.children:
            text += self.ast_to_text(child, indent + 2)

        return text


class CFGBuilder:
    def __init__(self, code, pl):
        self.code = code
        self.pl = pl
        self.graph = nx.DiGraph()
        self.node_counter = 0
        self.stack = []
        self.node_labels = {}
        self.current_node = None
        self.build_cfg()

    def build_cfg(self):
        lines = [line.strip() for line in self.code.split('\n') if line.strip()]
        self.current_node = self.new_node("ENTRY")
        self.line_types = self.annotate_line_types(lines)
        self.line_index = 0
        self.process_block(self.current_node)

    def process_block(self, prev_node):
        while self.line_index < len(self.line_types):
            line, line_type = self.line_types[self.line_index]
            self.line_index += 1

            if line_type in ("IF", "WHILE", "FOR", "SWITCH", "TRY", "CATCH", "FINALLY"):
                prev_node = self.process_conditional_or_loop(prev_node, line_type, line)
            elif line_type == "CLOSE":
                if self.stack:
                    prev_node, _ = self.stack.pop()
            elif line.startswith(("return", "break", "continue", "goto")):
                stmt_node = self.new_node("STMT")
                self.graph.add_edge(prev_node, stmt_node)
                exit_node = self.new_node("EXIT")
                self.graph.add_edge(stmt_node, exit_node)
                return exit_node
            else:
                stmt_node = self.new_node("STMT")
                self.graph.add_edge(prev_node, stmt_node)
                prev_node = stmt_node

        exit_node = self.new_node("EXIT")
        self.graph.add_edge(prev_node, exit_node)
        return exit_node

    def process_conditional_or_loop(self, prev_node, line_type, line):
        condition_node = self.new_node(line_type)
        self.graph.add_edge(prev_node, condition_node)
        self.stack.append((condition_node, None))

        end_of_block_node = self.process_block(condition_node)

        if line_type == "IF" and self.line_index < len(self.line_types) and self.line_types[self.line_index][1] == "ELSE":
            self.line_index += 1
            else_node = self.new_node("ELSE")
            self.graph.add_edge(condition_node, else_node)
            self.stack[-1] = (end_of_block_node, else_node)
            end_of_else_block = self.process_block(else_node)
            join_node = self.new_node("JOIN")
            self.graph.add_edge(end_of_block_node, join_node)
            self.graph.add_edge(end_of_else_block, join_node)
            end_of_block_node = join_node

        if line_type in ("WHILE", "FOR"):
            self.graph.add_edge(end_of_block_node, condition_node)

        return end_of_block_node

    def new_node(self, label):
        self.node_counter += 1
        node_id = self.node_counter
        self.graph.add_node(node_id)
        self.node_labels[node_id] = label
        return node_id

    def annotate_line_types(self, lines):
        line_types = []
        for line in lines:
            line_type = self.determine_line_type(line)
            line_types.append((line, line_type))
        return line_types

    def determine_line_type(self, line):
        line = line.strip().lower()

        if self.pl == "Java":
            if "if" in line and "else" in line:
                return "ELSE_IF"
            elif "if" in line:
                return "IF"
            elif "else" in line:
                return "ELSE"
            elif "while" in line:
                return "WHILE"
            elif "do" in line:
                return "DO_WHILE"
            elif "for" in line:
                return "FOR"
            elif "switch" in line:
                return "SWITCH"
            elif "case" in line:
                return "CASE"
            elif "default" in line:
                return "DEFAULT"
            elif "try" in line:
                return "TRY"
            elif "catch" in line:
                return "CATCH"
            elif "finally" in line:
                return "FINALLY"
            elif "}" in line:
                return "CLOSE"
            elif "return" in line:
                return "RETURN"
            else:
                return "STATEMENT"
        elif self.pl == "C++":
            if "if" in line and "else" in line:
                return "ELSE_IF"
            elif "if" in line:
                return "IF"
            elif "else" in line:
                return "ELSE"
            elif "while" in line:
                return "WHILE"
            elif "do" in line:
                return "DO_WHILE"
            elif "for" in line:
                return "FOR"
            elif "switch" in line:
                return "SWITCH"
            elif "case" in line:
                return "CASE"
            elif "default" in line:
                return "DEFAULT"
            elif "try" in line:
                return "TRY"
            elif "catch" in line:
                return "CATCH"
            elif "finally" in line:
                return "FINALLY"
            elif "}" in line:
                return "CLOSE"
            elif "return" in line:
                return "RETURN"
            elif "break" in line:
                return "BREAK"
            elif "continue" in line:
                return "CONTINUE"
            elif "goto" in line:
                return "GOTO"
            else:
                return "STATEMENT"
        else:
            return "UNKNOWN"

    def calculate_width(self):
        if not self.graph.nodes:
            return 0

        visited = set()
        queue = [(self.current_node, 0)]
        width_by_level = {}
        max_width = 0

        while queue:
            node, depth = queue.pop(0)

            width_by_level[depth] = width_by_level.get(depth, 0) + 1
            max_width = max(max_width, width_by_level.get(depth, 0))

            for neighbor in self.graph.successors(node):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))

        return max_width

    def navigate_next(self, current_node, visited):
        for successor in self.graph.successors(current_node):
            if successor not in visited:
                return successor
        return None

    def calculate_depth(self):
        if not self.graph.nodes:
            return 0

        max_depth = 0
        stack = [(1, 1, {1})]

        while stack:
            current_node, current_depth, current_path = stack.pop()
            max_depth = max(max_depth, current_depth)

            for neighbor in self.graph.successors(current_node):
                if neighbor not in current_path:
                    new_path = current_path.copy()
                    new_path.add(neighbor)
                    stack.append((neighbor, current_depth + 1, new_path))

        return max_depth

    def count_nodes(self):
        return self.graph.number_of_nodes()

    def count_edges(self):
        return self.graph.number_of_edges()

    def cfg_to_text(self):
        def format_label(label):
            label = label.strip()
            keywords = {"if", "while", "for", "switch", "return", "break", "continue",
                        "goto", "else", "exit", "stmt", "entry", "join", "try", "catch", "finally", "do"}
            parts = label.split()
            for i, part in enumerate(parts):
                if part.lower() in keywords:
                    parts[i] = part.upper()
                else:
                    parts[i] = part.lower()
            return "_".join(parts)

        text = "Control Flow Graph:\n"
        for node in sorted(self.graph.nodes):
            label = self.node_labels.get(node, str(node))
            node_line = f"{node}_{format_label(label)}"
            text += node_line + "\n"
            for succ in self.graph.successors(node):
                succ_label = self.node_labels.get(succ, str(succ))
                edge_line = f"  -> {succ}_{format_label(succ_label)}"
                text += edge_line + "\n"
        return text

    def get_edges_labels(self):
        """Return edges and labels with numeric node IDs for graph kernels."""
        labels = self.node_labels.copy()
        edges = list(self.graph.edges())
        return edges, labels

class DDGBuilder:
    def __init__(self, code, pl, external_vars=None):
        self.code = code
        self.pl = pl
        self.graph = {}
        self.variables = {}
        self.external_vars = external_vars if external_vars else set()
        self.node_counter = 0
        self.build_ddg()

    def build_ddg(self):
        lines = [line.strip() for line in self.code.split('\n') if line.strip()]

        for line_num, line in enumerate(lines):
            def_vars = set()
            use_vars = set()
            stripped_line = line.strip()

            if self.pl == "Java":
                method_def_match = re.match(r'(public|private|protected)?\s*(static\s+)?[\w<>\[\]]+\s+\w+\s*\(([^)]*)\)', stripped_line)
                if method_def_match:
                    param_list = method_def_match.group(3)
                    params = [param.strip() for param in param_list.split(',') if param.strip()]
                    for param in params:
                        if ' ' in param:
                            var_name = param.split()[-1]
                            def_vars.add(var_name)
                elif stripped_line.startswith(('for', 'while', 'do')):
                    if stripped_line.startswith('for'):
                        parts = [p.strip() for p in stripped_line[stripped_line.find('(')+1:stripped_line.rfind(')')].split(';')]
                        if len(parts) >= 1:
                            init_part = parts[0]
                            if any(kw in init_part for kw in ['int', 'float', 'double', 'char', 'boolean', 'byte', 'short', 'long']):
                                var_decl = init_part.split('=')
                                if len(var_decl) > 1:
                                    var_name = var_decl[0].split()[-1].strip()
                                    def_vars.add(var_name)
                        if len(parts) >= 2:
                            use_vars.update(self.extract_java_variables(parts[1]))
                        if len(parts) >= 3:
                            use_vars.update(self.extract_java_variables(parts[2]))
                    elif stripped_line.startswith('while') or ('while' in stripped_line and line_num > 0 and 'do' in lines[line_num - 1]):
                        cond_start = stripped_line.find('(') + 1
                        cond_end = stripped_line.rfind(')')
                        condition = stripped_line[cond_start:cond_end]
                        use_vars.update(self.extract_java_variables(condition))
                elif any(kw in stripped_line for kw in ['int ', 'float ', 'double ', 'char ', 'boolean ', 'byte ', 'short ', 'long ']) and '=' in stripped_line:
                    parts = stripped_line.split('=')
                    lhs = parts[0].strip()
                    rhs = '='.join(parts[1:]).strip()
                    var_name = lhs.split()[-1].replace(';', '').strip()
                    def_vars.add(var_name)
                    use_vars.update(self.extract_java_variables(rhs))
                elif '=' in stripped_line and not stripped_line.startswith(('if', 'switch', 'case', 'return', 'break', 'continue')):
                    parts = stripped_line.split('=')
                    lhs = parts[0].strip()
                    rhs = '='.join(parts[1:]).strip()
                    def_vars.update(self.extract_java_variables(lhs))
                    use_vars.update(self.extract_java_variables(rhs))
                elif '(' in stripped_line and ')' in stripped_line and not stripped_line.startswith(('if', 'while', 'for', 'switch')):
                    use_vars.update(self.extract_java_variables(stripped_line))
                else:
                    use_vars.update(self.extract_java_variables(stripped_line))
                java_keywords = {
                    'int', 'float', 'double', 'char', 'boolean', 'byte', 'short', 'long', 'void',
                    'class', 'public', 'private', 'protected', 'static', 'final',
                    'if', 'else', 'while', 'for', 'do', 'switch', 'case', 'break', 'continue',
                    'return', 'new', 'this', 'super', 'true', 'false', 'null',
                    'System', 'out', 'println', 'print'
                }
                use_vars = {v for v in use_vars if v not in java_keywords}
                def_vars = {v for v in def_vars if v not in java_keywords}

            elif self.pl == "C++":
                method_def_match = re.match(r'(public|private|protected)?\s*(static\s+)?[\w<>\[\]]+\s+\w+\s*\(([^)]*)\)', stripped_line)
                if method_def_match:
                    param_list = method_def_match.group(3)
                    params = [param.strip() for param in param_list.split(',') if param.strip()]
                    for param in params:
                        if ' ' in param:
                            var_name = param.split()[-1]
                            def_vars.add(var_name)
                elif stripped_line.startswith(('for', 'while', 'do')):
                    if stripped_line.startswith('for'):
                        parts = [p.strip() for p in stripped_line[stripped_line.find('(')+1:stripped_line.rfind(')')].split(';')]
                        if len(parts) >= 1:
                            init_part = parts[0]
                            if any(kw in init_part for kw in ['int', 'float', 'double', 'char', 'bool', 'short', 'long', 'double', 'long double']):
                                var_decl = init_part.split('=')
                                if len(var_decl) > 1:
                                    var_name = var_decl[0].split()[-1].replace('*', '').replace('&', '').strip()
                                    def_vars.add(var_name)
                        if len(parts) >= 2:
                            use_vars.update(self.extract_cpp_variables(parts[1]))
                        if len(parts) >= 3:
                            use_vars.update(self.extract_cpp_variables(parts[2]))
                    elif stripped_line.startswith('while') or ('while' in stripped_line and line_num > 0 and 'do' in lines[line_num - 1]):
                        cond_start = stripped_line.find('(') + 1
                        cond_end = stripped_line.rfind(')')
                        condition = stripped_line[cond_start:cond_end]
                        use_vars.update(self.extract_cpp_variables(condition))
                elif any(kw in stripped_line for kw in ['int ', 'float ', 'double ', 'char ', 'bool ', 'short ', 'long ', 'double ', 'long double ']) and '=' in stripped_line:
                    parts = stripped_line.split('=')
                    lhs = parts[0].strip()
                    rhs = '='.join(parts[1:]).strip()
                    var_name = lhs.split()[-1].replace(';', '').replace('*', '').replace('&', '').strip()
                    def_vars.add(var_name)
                    use_vars.update(self.extract_cpp_variables(rhs))
                elif '=' in stripped_line and not stripped_line.startswith(('if', 'switch', 'case', 'return', 'break', 'continue', 'goto')):
                    parts = stripped_line.split('=')
                    lhs = parts[0].strip()
                    rhs = '='.join(parts[1:]).strip()
                    def_vars.update(self.extract_cpp_variables(lhs))
                    use_vars.update(self.extract_cpp_variables(rhs))
                elif '(' in stripped_line and ')' in stripped_line and not stripped_line.startswith(('if', 'while', 'for', 'switch')):
                    use_vars.update(self.extract_cpp_variables(stripped_line))
                else:
                    use_vars.update(self.extract_cpp_variables(stripped_line))
                cpp_keywords = {
                    'int', 'float', 'double', 'char', 'bool', 'short', 'long', 'double', 'long double', 'void',
                    'class', 'public', 'private', 'protected', 'static', 'const', 'virtual', 'friend', 'inline', 'explicit', 'mutable',
                    'if', 'else', 'while', 'for', 'do', 'switch', 'case', 'break', 'continue', 'goto',
                    'return', 'new', 'delete', 'this', 'super', 'true', 'false', 'nullptr',
                    'std', 'cout', 'cin', 'endl'
                }
                use_vars = {v for v in use_vars if v not in cpp_keywords}
                def_vars = {v for v in def_vars if v not in cpp_keywords}

            node_id = self.new_node(f"Line {line_num + 1}")
            self.graph[node_id] = {'line_num': line_num, 'dependencies': []}

            for var in use_vars:
                if var in self.variables:
                    for def_node in self.variables[var]:
                        self.graph[def_node]['dependencies'].append((node_id, var, "Data"))
                elif var in self.external_vars:
                    self.graph[node_id]['dependencies'].append(("EXT_" + var, var, "Data"))

            for var in def_vars:
                if var not in self.variables:
                    self.variables[var] = []
                self.variables[var].append(node_id)

            if stripped_line.startswith(('if', 'while', 'for', 'switch', 'try', 'catch', 'finally')):
                next_line_node = self.get_node_for_line(line_num + 1)
                if next_line_node:
                    self.graph[node_id]['dependencies'].append((next_line_node, None, "Control"))


    def extract_java_variables(self, expression):
        variables = set()

        no_strings = re.sub(r'"[^"]*"', '', expression)
        no_strings = re.sub(r"'[^']*'", '', no_strings)

        no_methods = re.sub(r'\.\w+\([^)]*\)', '', no_strings)

        variables.update(re.findall(r'(?<![\.\w])([a-zA-Z_]\w*)\b(?![\(\w])', no_methods))

        variables.update(re.findall(r'\b([a-zA-Z_]\w*)\s*\[', no_methods))

        qualified = re.findall(r'(?:^|\.)([a-zA-Z_]\w*)', no_methods)

        java_keywords = {'this', 'super', 'class', 'new'}
        variables.update(q for q in qualified
                         if not q[0].isupper() and q not in java_keywords)

        return variables

    def extract_cpp_variables(self, expression):
        variables = set()

        no_strings = re.sub(r'"[^"]*"', '', expression)
        no_strings = re.sub(r"'[^']*'", '', no_strings)

        no_method_calls = re.sub(r'\b\w+\s*\(.*?\)', '', no_strings)

        variables.update(re.findall(r'(?<![>\w])([a-zA-Z_]\w*)\b(?![\w\(])', no_method_calls))

        variables.update(re.findall(r'\b([a-zA-Z_]\w*)\s*\[', no_strings))

        cpp_keywords = {
            'alignas', 'alignof', 'and', 'and_eq', 'asm', 'atomic_cancel', 'atomic_commit',
            'atomic_noexcept', 'auto', 'bitand', 'bitor', 'bool', 'break', 'case', 'catch',
            'char', 'char8_t', 'char16_t', 'char32_t', 'class', 'compl', 'concept', 'const',
            'consteval', 'constexpr', 'constinit', 'const_cast', 'continue', 'co_await',
            'co_cancel', 'co_for', 'co_induce', 'co_return', 'co_spawn', 'co_yield', 'decltype',
            'default', 'delete', 'do', 'double', 'dynamic_cast', 'else', 'enum', 'explicit',
            'export', 'extern', 'false', 'float', 'for', 'friend', 'goto', 'if', 'inline',
            'int', 'long', 'mutable', 'namespace', 'new', 'noexcept', 'not', 'not_eq',
            'nullptr', 'operator', 'or', 'or_eq', 'private', 'protected', 'public', 'reflexpr',
            'register', 'reinterpret_cast', 'requires', 'return', 'short', 'signed', 'sizeof',
            'static', 'static_assert', 'static_cast', 'struct', 'switch', 'synchronized',
            'template', 'this', 'thread_local', 'throw', 'true', 'try', 'typedef', 'typeid',
            'typename', 'union', 'unsigned', 'using', 'virtual', 'void', 'volatile', 'wchar_t',
            'while', 'xor', 'xor_eq', 'std', 'cout', 'cin', 'endl'
        }

        variables = {v for v in variables if v not in cpp_keywords}

        return variables


    def new_node(self, label):
        self.node_counter += 1
        return f"DDG_{self.node_counter} [{label}]"

    def get_node_for_line(self, line_num):
        for node_id, data in self.graph.items():
            if data['line_num'] == line_num:
                return node_id
        return None

    def ddg_to_text(self):
        """Represent the DDG as a textual description with improved clarity."""
        text = "Data Dependency Graph:\n\n"
        text += "Nodes:\n"
        all_nodes_in_dependencies = set()
        for node_id, data in self.graph.items():
            for dependency in data['dependencies']:
                all_nodes_in_dependencies.add(dependency[0].split('[')[0].strip())
                all_nodes_in_dependencies.add(node_id.split('[')[0].strip())


        for node_id, data in self.graph.items():
            node_label = node_id.split('[')[0].strip()
            if node_label.startswith("DDG_"):
                text += f"  {node_label} [{data['line_num'] + 1}]\n"

        ext_nodes_printed = set()
        for node_id, data in self.graph.items():
             for dependency in data['dependencies']:
                target_node = dependency[0]
                if target_node.startswith("EXT_") and target_node not in ext_nodes_printed:
                    text += f"  {target_node} // External definition\n"
                    ext_nodes_printed.add(target_node)

        for var in self.external_vars:
            ext_label = f"EXT_{var}"
            if ext_label not in ext_nodes_printed:
                text += f"  {ext_label} // External definition\n"
                ext_nodes_printed.add(ext_label)


        text += "\nDependencies:\n"
        for node_id, data in self.graph.items():
            for dependency in data['dependencies']:
                target_node, var, dep_type = dependency
                source_node_label = node_id.split('[')[0].strip()
                target_node_label = target_node.split('[')[0].strip() if '[' in target_node else target_node
                text += f"  {source_node_label} --> {target_node_label} [{dep_type}: {var}]\n"


        return text


    def calculate_depth(self):
        """Calculate the maximum depth of the DDG using iterative DFS,
        considering only nodes listed in Dependencies."""
        if not self.graph:
            return 0

        digraph = nx.DiGraph()

        node_id_to_int = {}
        int_counter = 0

        for node_id, data in self.graph.items():
            source_label = node_id.split('[')[0].strip()
            if source_label not in node_id_to_int:
                 node_id_to_int[source_label] = int_counter
                 int_counter += 1

            for dep in data['dependencies']:
                target_label = dep[0].split('[')[0].strip()
                if target_label not in node_id_to_int:
                    node_id_to_int[target_label] = int_counter
                    int_counter += 1

                digraph.add_edge(node_id_to_int[source_label], node_id_to_int[target_label])

        if not digraph.nodes:
            return 0

        max_depth = 0


        source_nodes = [node for node, degree in digraph.in_degree() if degree == 0]

        if not source_nodes and digraph.nodes:

             source_nodes = [next(iter(digraph.nodes))]

        for source in source_nodes:
            max_len = 0

            stack = [(source, 1, {source})]
            while stack:
                u, depth, path = stack.pop()
                max_len = max(max_len, depth)

                for v in digraph.successors(u):
                    if v not in path:
                        new_path = path.copy()
                        new_path.add(v)
                        stack.append((v, depth + 1, new_path))

            max_depth = max(max_depth, max_len)


        return max_depth

    def calculate_width(self):
        """Calculate the maximum width of the DDG (approximate based on nodes involved)."""
        return self.count_nodes()


    def count_nodes(self):
        """Count the total number of nodes in the DDG, including external nodes."""
        ddg_text = self.ddg_to_text()
        nodes = set()

        for line in ddg_text.splitlines():
            if line.startswith("  DDG_"):
                nodes.add(line.split("[")[0].strip())
            elif line.startswith("  EXT_"):
                nodes.add(line.split("//")[0].strip())

        return len(nodes)


    def count_edges(self):
        """Count the total number of edges in the DDG,
        considering only edges listed in Dependencies."""
        ddg_text = self.ddg_to_text()
        edge_count = 0

        for line in ddg_text.splitlines():
            if line.startswith("  ") and "-->" in line:
                edge_count += 1

        return edge_count


    def count_variables(self):
        """Count the total number of unique variables in the DDG."""
        return len(self.variables)

def calculate_ast_ged(text1: str, text2: str) -> int:
    lines1 = [line.strip().split(":")[0] if ":" in line else line.strip()
             for line in text1.strip().split("\n") if line.strip()]
    lines2 = [line.strip().split(":")[0] if ":" in line else line.strip()
             for line in text2.strip().split("\n") if line.strip()]

    len1, len2 = len(lines1), len(lines2)
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]

    for i in range(len1 + 1):
        for j in range(len2 + 1):
            if i == 0:
                dp[i][j] = j
            elif j == 0:
                dp[i][j] = i
            elif lines1[i - 1] == lines2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j],
                                   dp[i][j - 1],
                                   dp[i - 1][j - 1])

    return dp[len1][len2]

def parse_cfg(text):
    nodes = set()
    edges = set()
    lines = text.strip().splitlines()

    current_src = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("->"):
            if current_src is None:
                    continue
            m_target = re.match(r"->\s*(\d+)_([a-zA-Z_]+)", stripped)
            if m_target:
                tgt = m_target.group(0)[3:].strip()
                edges.add((current_src, tgt))
                nodes.add(tgt)
        else:
            m_node = re.match(r"(\d+)_([a-zA-Z_]+)", stripped)
            if m_node:
                current_src = stripped
                nodes.add(current_src)

    return nodes, edges



def calculate_cfg_ged(text1: str, text2: str) -> int:
    nodes1, edges1 = parse_cfg(text1)
    nodes2, edges2 = parse_cfg(text2)

    edge_diff = len(edges1.symmetric_difference(edges2))

    return edge_diff

def calculate_ddg_ged(ddg1: str, ddg2: str) -> int:
    def extract_dependency_nodes(text):

        lines = text.strip().split("\n")
        nodes = set()
        recording = False
        for line in lines:
            if line.startswith("Dependencies:"):
                recording = True
                continue
            if recording and "-->" in line:
                parts = line.split("-->")

                left = parts[0].strip()

                right = parts[1].strip().split()[0]
                nodes.add(left)
                nodes.add(right)
        return list(nodes)

    nodes1 = extract_dependency_nodes(ddg1)
    nodes2 = extract_dependency_nodes(ddg2)

    len1, len2 = len(nodes1), len(nodes2)

    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]

    for i in range(len1 + 1):
        for j in range(len2 + 1):
            if i == 0:
                dp[i][j] = j
            elif j == 0:
                dp[i][j] = i
            elif nodes1[i - 1] == nodes2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j],
                                   dp[i][j - 1],
                                   dp[i - 1][j - 1])

    return dp[len1][len2]

def calculate_graph_embedding(graph_text):
    """Calculates a single embedding for a given textual graph representation."""
    if not graph_text:
        return []

    embedding = model.encode(graph_text)
    return embedding.tolist()

def calculate_cosine_distance(embedding1, embedding2):
    """Calculates the cosine similarity between two embeddings."""
    if not embedding1 or not embedding2:
        return -1

    vec1 = np.array(embedding1).reshape(1, -1)
    vec2 = np.array(embedding2).reshape(1, -1)

    return cosine_similarity(vec1, vec2)[0][0]

def calculate_euclidean_distance(embedding1, embedding2):
    """Calculates the Euclidean distance between two embeddings."""
    if not embedding1 or not embedding2:
        return -1

    vec1 = np.array(embedding1)
    vec2 = np.array(embedding2)

    return np.linalg.norm(vec1 - vec2)


def prepare_graph_for_grakel(edges, labels):
    """
    Returns: (edge_list, labels_dict) with integer 0..n-1 node ids, labels as strings,
    and at least one edge (we add self-loops if none).
    """
    if not labels:
        labels = {0: "empty"}
        edges = []

    sorted_ids = sorted(labels.keys())
    node_map = {orig: i for i, orig in enumerate(sorted_ids)}

    int_edges = []
    for src, dst in edges:
        if src in node_map and dst in node_map:
            int_edges.append((node_map[src], node_map[dst]))

    int_labels = {node_map[orig]: str(lbl) for orig, lbl in labels.items()}

    if not int_edges:
        int_edges = [(i, i) for i in range(len(int_labels))]

    return int_edges, int_labels

def to_grakel_graph(edges, labels):
    """
    Convert edge list + labels dict into an explicit grakel.Graph object.
    Grakel accepts Graph(adjacency/list-of-edges, node_labels, graph_format)
    We'll pass edges list and labels as the second argument.
    """

    return GrakelGraph(edges, node_labels=labels)

def validate_graph_tuple(x):
    """Return a short debug string for a graph structure."""
    if not isinstance(x, (list, tuple)):
        return f"type={type(x)}"
    if len(x) != 2:
        return f"len={len(x)}"
    edges, labels = x
    return f"edges_type={type(edges)}, edges_len={len(edges)}, labels_type={type(labels)}, labels_len={len(labels)}"


def calculate_kernel_similarities(student_graph, reference_graph):
    """
    Calculate multiple graph kernel similarities using GraKeL.
    Returns a dictionary of kernel_name -> similarity_value.
    """
    similarities = {}

    # Prepare graphs for GraKeL
    s_edges, s_labels = prepare_graph_for_grakel(*student_graph)
    r_edges, r_labels = prepare_graph_for_grakel(*reference_graph)
    X = [to_grakel_graph(s_edges, s_labels), to_grakel_graph(r_edges, r_labels)]

    for name, kernel_fn in GRAPH_KERNELS.items():
        try:
            #print(f"\nRunning kernel: {name}")
            kernel = kernel_fn()

            if name == "EdgeHistogram":
                has_edge_labels = all(
                    g.get_labels(purpose="any", label_type="edge") for g in X
                )
                if not has_edge_labels:
                    similarities[name] = None
                    continue

            K_matrix = kernel.fit_transform(X)

            sim = float(np.nan_to_num(K_matrix[0, 1]))
            similarities[name] = sim

        except Exception as e:
            similarities[name] = None

    similarities = {k: (v if v is not None else -1) for k, v in similarities.items()}

    return similarities



def calculate_basic_metrics(code, pl):
    return {
        'ELOC': calculate_eloc(code, pl),
        'CC': calculate_cyclomatic_complexity(code, pl),
        'LLOC': calculate_lloc(code, pl),
        'Operands_Operators': calculate_operands_operators(code, pl)
    }

def calculate_metrics(student_code, builderR, cfgR, ddgR, pl):
    student_metrics = calculate_basic_metrics(student_code, pl)
    astTextS = cfgTextS = ddgTextS = ""

    ast_kernel_similarities = {f'AST_{k}_Similarity': -1 for k in GRAPH_KERNELS.keys()}
    cfg_kernel_similarities = {f'CFG_{k}_Similarity': -1 for k in GRAPH_KERNELS.keys()}
    ddg_kernel_similarities = {f'DDG_{k}_Similarity': -1 for k in GRAPH_KERNELS.keys()}

    student_ast_embedding = []
    student_cfg_embedding = []
    student_ddg_embedding = []
    ast_embedding_cosine = ast_embedding_euclidean = -1
    cfg_embedding_cosine = cfg_embedding_euclidean = -1
    ddg_embedding_cosine = ddg_embedding_euclidean = -1


    # ---------------- AST ----------------
    try:
        astTextR = builderR.ast_to_text()
        builderS = ASTBuilder(student_code.splitlines(), pl)
        astS = builderS.build_ast()
        astTextS = builderS.ast_to_text()

        ast_graph_data_R = parse_text_graph(astTextR)
        ast_graph_data_S = parse_text_graph(astTextS)

        kernel_results = calculate_kernel_similarities(ast_graph_data_S, ast_graph_data_R)
        for k, v in kernel_results.items():
            ast_kernel_similarities[f'AST_{k}_Similarity'] = v

        depthS = builderS.calculate_depth()
        widthS = builderS.calculate_width()
        nodes_countS = builderS.count_nodes()
        ast_edge_countS = builderS.count_edges()
        ast_ged = calculate_ast_ged(astTextR, astTextS)

        ref_ast_embedding = calculate_graph_embedding(astTextR)
        student_ast_embedding = calculate_graph_embedding(astTextS)
        ast_embedding_cosine = calculate_cosine_distance(ref_ast_embedding, student_ast_embedding)
        ast_embedding_euclidean = calculate_euclidean_distance(ref_ast_embedding, student_ast_embedding)


    except Exception as e:
        print(f"Error calculating AST metrics: {e}")
        depthS, widthS, nodes_countS, ast_edge_countS, ast_ged = [-1] * 5
        astTextS = ""
        student_ast_embedding = []

    # ---------------- CFG ----------------
    try:
        cfgTextR = cfgR.cfg_to_text()
        cfg_builderS = CFGBuilder(student_code, pl)
        cfgTextS = cfg_builderS.cfg_to_text()

        cfg_graph_data_R = parse_text_graph(cfgTextR)
        cfg_graph_data_S = parse_text_graph(cfgTextS)

        kernel_results = calculate_kernel_similarities(cfg_graph_data_S, cfg_graph_data_R)
        for k, v in kernel_results.items():
            cfg_kernel_similarities[f'CFG_{k}_Similarity'] = v

        cfg_depth = cfg_builderS.calculate_depth()
        cfg_width = cfg_builderS.calculate_width()
        cfg_node_count = cfg_builderS.count_nodes()
        cfg_edge_countS = cfg_builderS.count_edges()
        cfg_ged = calculate_cfg_ged(cfgTextR, cfgTextS)

        ref_cfg_embedding = calculate_graph_embedding(cfgTextR)
        student_cfg_embedding = calculate_graph_embedding(cfgTextS)
        cfg_embedding_cosine = calculate_cosine_distance(ref_cfg_embedding, student_cfg_embedding)
        cfg_embedding_euclidean = calculate_euclidean_distance(ref_cfg_embedding, student_cfg_embedding)


    except Exception as e:
        print(f"Error calculating CFG metrics: {e}")
        cfg_depth, cfg_width, cfg_node_count, cfg_edge_countS, cfg_ged = [-1] * 5
        cfgTextS = ""
        student_cfg_embedding = []

    # ---------------- DDG ----------------
    try:
        ddgTextR = ddgR.ddg_to_text()
        ddg_builderS = DDGBuilder(student_code, pl)
        ddgTextS = ddg_builderS.ddg_to_text()

        ddg_graph_data_R = parse_text_graph(ddgTextR)
        ddg_graph_data_S = parse_text_graph(ddgTextS)

        kernel_results = calculate_kernel_similarities(ddg_graph_data_S, ddg_graph_data_R)
        for k, v in kernel_results.items():
            ddg_kernel_similarities[f'DDG_{k}_Similarity'] = v

        ddg_depth = ddg_builderS.calculate_depth()
        ddg_width = ddg_builderS.calculate_width()
        ddg_node_count = ddg_builderS.count_nodes()
        ddg_edge_count = ddg_builderS.count_edges()
        ddg_var_count = ddg_builderS.count_variables()
        ddg_ged = calculate_ddg_ged(ddgTextR, ddgTextS)

        ref_ddg_embedding = calculate_graph_embedding(ddgTextR)
        student_ddg_embedding = calculate_graph_embedding(ddgTextS)
        ddg_embedding_cosine = calculate_cosine_distance(ref_ddg_embedding, student_ddg_embedding)
        ddg_embedding_euclidean = calculate_euclidean_distance(ref_ddg_embedding, student_ddg_embedding)

    except Exception as e:
        print(f"Error calculating DDG metrics: {e}")
        ddg_depth, ddg_width, ddg_node_count, ddg_edge_count, ddg_var_count, ddg_ged = [-1] * 6
        ddgTextS = ""
        student_ddg_embedding = []

    # ---------------- RETURN ----------------
    return {
        **student_metrics,

        # AST metrics
        'AST_Tree_Depth': depthS,
        'AST_Tree_Width': widthS,
        'AST_Node_Count': nodes_countS,
        'AST_Edge_Count': ast_edge_countS,
        'AST_GED': ast_ged,
        'AST_Embedding_Cosine_Distance': ast_embedding_cosine,
        'AST_Embedding_Euclidean_Distance': ast_embedding_euclidean,
        'Student_AST_Embedding': student_ast_embedding,
        'AST_Graph': astTextS,
        **ast_kernel_similarities,

        # CFG metrics
        'CFG_Tree_Depth': cfg_depth,
        'CFG_Tree_Width': cfg_width,
        'CFG_Node_Count': cfg_node_count,
        'CFG_Edge_Count': cfg_edge_countS,
        'CFG_GED': cfg_ged,
        'CFG_Embedding_Cosine_Distance': cfg_embedding_cosine,
        'CFG_Embedding_Euclidean_Distance': cfg_embedding_euclidean,
        'Student_CFG_Embedding': student_cfg_embedding,
        'CFG_Graph': cfgTextS,
        **cfg_kernel_similarities,

        # DDG metrics
        'DDG_Tree_Depth': ddg_depth,
        'DDG_Tree_Width': ddg_width,
        'DDG_Node_Count': ddg_node_count,
        'DDG_Edge_Count': ddg_edge_count,
        'DDG_Var_Count': ddg_var_count,
        'DDG_GED': ddg_ged,
        'DDG_Embedding_Cosine_Distance': ddg_embedding_cosine,
        'DDG_Embedding_Euclidean_Distance': ddg_embedding_euclidean,
        'Student_DDG_Embedding': student_ddg_embedding,
        'DDG_Graph': ddgTextS,
        **ddg_kernel_similarities,
    }

def create_connection(db_file):
    """Create a database connection to the SQLite database specified by db_file"""
    conn = None
    try:
        conn = sqlite3.connect(db_file)
        return conn
    except sqlite3.Error as e:
        print(e)
    return conn

def create_table(conn):
    """Create a table to store code metrics and graph data (updated columns for student embeddings and Euclidean distance)"""
    sql = """
    CREATE TABLE IF NOT EXISTS code_metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        PL TEXT,
        Exam_Name TEXT,
        File_Name TEXT,
        Student_ID TEXT,
        Question_ID TEXT,
        Segment_ID TEXT,
        Ref_File TEXT,
        Ref_ELOC INTEGER,
        Ref_CC REAL,
        Ref_LLOC INTEGER,
        Ref_Operands_Operators INTEGER,
        Ref_AST_Tree_Depth INTEGER,
        Ref_AST_Tree_Width INTEGER,
        Ref_AST_Node_Count INTEGER,
        Ref_AST_Edge_Count INTEGER,
        Ref_CFG_Tree_Depth INTEGER,
        Ref_CFG_Tree_Width INTEGER,
        Ref_CFG_Node_Count INTEGER,
        Ref_CFG_Edge_Count INTEGER,
        Ref_DDG_Tree_Depth INTEGER,
        Ref_DDG_Tree_Width INTEGER,
        Ref_DDG_Node_Count INTEGER,
        Ref_DDG_Edge_Count INTEGER,
        Ref_DDG_Var_Count INTEGER,
        Ref_AST_Embedding TEXT,
        Ref_CFG_Embedding TEXT,
        Ref_DDG_Embedding TEXT,
        Student_AST_Embedding TEXT,
        Student_CFG_Embedding TEXT,
        Student_DDG_Embedding TEXT,
        ELOC INTEGER,
        CC REAL,
        LLOC INTEGER,
        Operands_Operators INTEGER,
        AST_Tree_Depth INTEGER,
        AST_Tree_Width INTEGER,
        AST_Node_Count INTEGER,
        AST_Edge_Count INTEGER,
        AST_GED INTEGER,
        AST_Embedding_Cosine_Distance REAL,
        AST_Embedding_Euclidean_Distance REAL,
        CFG_Tree_Depth INTEGER,
        CFG_Tree_Width INTEGER,
        CFG_Node_Count INTEGER,
        CFG_Edge_Count INTEGER,
        CFG_GED INTEGER,
        CFG_Embedding_Cosine_Distance REAL,
        CFG_Embedding_Euclidean_Distance REAL,
        DDG_Tree_Depth INTEGER,
        DDG_Tree_Width INTEGER,
        DDG_Node_Count INTEGER,
        DDG_Edge_Count INTEGER,
        DDG_Var_Count INTEGER,
        DDG_GED INTEGER,
        DDG_Embedding_Cosine_Distance REAL,
        DDG_Embedding_Euclidean_Distance REAL,
        AST_VertexHistogram_Similarity REAL,
        AST_EdgeHistogram_Similarity REAL,
        AST_WeisfeilerLehman_Similarity REAL,
        AST_WeisfeilerLehmanOA_Similarity REAL,
        AST_NeighborhoodHash_Similarity REAL,
        AST_Propagation_Similarity REAL,
        AST_ShortestPath_Similarity REAL,
        AST_GraphletSampling_Similarity REAL,
        AST_PyramidMatch_Similarity REAL,
        CFG_VertexHistogram_Similarity REAL,
        CFG_EdgeHistogram_Similarity REAL,
        CFG_WeisfeilerLehman_Similarity REAL,
        CFG_WeisfeilerLehmanOA_Similarity REAL,
        CFG_NeighborhoodHash_Similarity REAL,
        CFG_Propagation_Similarity REAL,
        CFG_ShortestPath_Similarity REAL,
        CFG_GraphletSampling_Similarity REAL,
        CFG_PyramidMatch_Similarity REAL,
        DDG_VertexHistogram_Similarity REAL,
        DDG_EdgeHistogram_Similarity REAL,
        DDG_WeisfeilerLehman_Similarity REAL,
        DDG_WeisfeilerLehmanOA_Similarity REAL,
        DDG_NeighborhoodHash_Similarity REAL,
        DDG_Propagation_Similarity REAL,
        DDG_ShortestPath_Similarity REAL,
        DDG_GraphletSampling_Similarity REAL,
        DDG_PyramidMatch_Similarity REAL,
        Ref_AST_Graph TEXT,
        Student_AST_Graph TEXT,
        Ref_CFG_Graph TEXT,
        Student_CFG_Graph TEXT,
        Ref_DDG_Graph TEXT,
        Student_DDG_Graph TEXT
    );
    """
    try:
        conn.executescript(sql)
    except sqlite3.Error as e:
        print("SQLite error:", e)


def insert_metrics(conn, metrics_data):
    """Insert a new row into the code_metrics table (updated columns)"""
    sql = """ INSERT INTO code_metrics(
                PL, Exam_Name, File_Name, Student_ID, Question_ID, Segment_ID, Ref_File,
                Ref_ELOC, Ref_CC, Ref_LLOC, Ref_Operands_Operators,
                Ref_AST_Tree_Depth, Ref_AST_Tree_Width, Ref_AST_Node_Count, Ref_AST_Edge_Count,
                Ref_CFG_Tree_Depth, Ref_CFG_Tree_Width, Ref_CFG_Node_Count, Ref_CFG_Edge_Count,
                Ref_DDG_Tree_Depth, Ref_DDG_Tree_Width, Ref_DDG_Node_Count, Ref_DDG_Edge_Count, Ref_DDG_Var_Count,
                Ref_AST_Embedding, Ref_CFG_Embedding, Ref_DDG_Embedding,
                Student_AST_Embedding, Student_CFG_Embedding, Student_DDG_Embedding,
                ELOC, CC, LLOC, Operands_Operators,
                AST_Tree_Depth, AST_Tree_Width, AST_Node_Count, AST_Edge_Count, AST_GED, AST_Embedding_Cosine_Distance,
                AST_Embedding_Euclidean_Distance, -- NEW
                CFG_Tree_Depth, CFG_Tree_Width, CFG_Node_Count, CFG_Edge_Count, CFG_GED, CFG_Embedding_Cosine_Distance,
                CFG_Embedding_Euclidean_Distance, -- NEW
                DDG_Tree_Depth, DDG_Tree_Width, DDG_Node_Count, DDG_Edge_Count, DDG_Var_Count, DDG_GED, DDG_Embedding_Cosine_Distance,
                DDG_Embedding_Euclidean_Distance, -- NEW
                AST_VertexHistogram_Similarity, AST_EdgeHistogram_Similarity, AST_WeisfeilerLehman_Similarity, AST_WeisfeilerLehmanOA_Similarity, AST_NeighborhoodHash_Similarity, AST_Propagation_Similarity, AST_ShortestPath_Similarity, AST_GraphletSampling_Similarity, AST_PyramidMatch_Similarity,
                CFG_VertexHistogram_Similarity, CFG_EdgeHistogram_Similarity, CFG_WeisfeilerLehman_Similarity, CFG_WeisfeilerLehmanOA_Similarity, CFG_NeighborhoodHash_Similarity, CFG_Propagation_Similarity, CFG_ShortestPath_Similarity, CFG_GraphletSampling_Similarity, CFG_PyramidMatch_Similarity,
                DDG_VertexHistogram_Similarity, DDG_EdgeHistogram_Similarity, DDG_WeisfeilerLehman_Similarity, DDG_WeisfeilerLehmanOA_Similarity, DDG_NeighborhoodHash_Similarity, DDG_Propagation_Similarity, DDG_ShortestPath_Similarity, DDG_GraphletSampling_Similarity, DDG_PyramidMatch_Similarity,
                Ref_AST_Graph, Student_AST_Graph, Ref_CFG_Graph, Student_CFG_Graph, Ref_DDG_Graph, Student_DDG_Graph
              ) VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,
                ?,?,?,?,?,?,?,?,?,?,?,
                ?,?,?,?,?,?,?,?,?,?,?,
                ?,?,?,?,?,?,?,?,?,?,?,
                ?,?,?,?,?,?,?,?,?,?,?,
                ?,?,?,?,?,?,?,?,?,?,?,
                ?,?,?,?,?,?,?,?,?,?,?,
                ?,?,?,?,?,?,?,?,?,?,?,
                ?
              ) """

    cur = conn.cursor()

    cur.execute(sql, (
        metrics_data['PL'],
        metrics_data['Exam_Name'],
        metrics_data['File_Name'],
        metrics_data['Student_ID'],
        metrics_data['Question_ID'],
        metrics_data['Segment_ID'],
        metrics_data['Ref_File'],
        metrics_data['Ref_ELOC'],
        metrics_data['Ref_CC'],
        metrics_data['Ref_LLOC'],
        metrics_data['Ref_Operands_Operators'],
        metrics_data['Ref_AST_Tree_Depth'],
        metrics_data['Ref_AST_Tree_Width'],
        metrics_data['Ref_AST_Node_Count'],
        metrics_data['Ref_AST_Edge_Count'],
        metrics_data['Ref_CFG_Tree_Depth'],
        metrics_data['Ref_CFG_Tree_Width'],
        metrics_data['Ref_CFG_Node_Count'],
        metrics_data['Ref_CFG_Edge_Count'],
        metrics_data['Ref_DDG_Tree_Depth'],
        metrics_data['Ref_DDG_Tree_Width'],
        metrics_data['Ref_DDG_Node_Count'],
        metrics_data['Ref_DDG_Edge_Count'],
        metrics_data['Ref_DDG_Var_Count'],
        json.dumps(metrics_data.get('Ref_AST_Embedding', [])),
        json.dumps(metrics_data.get('Ref_CFG_Embedding', [])),
        json.dumps(metrics_data.get('Ref_DDG_Embedding', [])),
        json.dumps(metrics_data.get('Student_AST_Embedding', [])),
        json.dumps(metrics_data.get('Student_CFG_Embedding', [])),
        json.dumps(metrics_data.get('Student_DDG_Embedding', [])),
        metrics_data['ELOC'],
        metrics_data['CC'],
        metrics_data['LLOC'],
        metrics_data['Operands_Operators'],
        metrics_data['AST_Tree_Depth'],
        metrics_data['AST_Tree_Width'],
        metrics_data['AST_Node_Count'],
        metrics_data['AST_Edge_Count'],
        metrics_data['AST_GED'],
        metrics_data.get('AST_Embedding_Cosine_Distance', -1),
        metrics_data.get('AST_Embedding_Euclidean_Distance', -1),
        metrics_data['CFG_Tree_Depth'],
        metrics_data['CFG_Tree_Width'],
        metrics_data['CFG_Node_Count'],
        metrics_data['CFG_Edge_Count'],
        metrics_data['CFG_GED'],
        metrics_data.get('CFG_Embedding_Cosine_Distance', -1),
        metrics_data.get('CFG_Embedding_Euclidean_Distance', -1),
        metrics_data['DDG_Tree_Depth'],
        metrics_data['DDG_Tree_Width'],
        metrics_data['DDG_Node_Count'],
        metrics_data['DDG_Edge_Count'],
        metrics_data['DDG_Var_Count'],
        metrics_data['DDG_GED'],
        metrics_data.get('DDG_Embedding_Cosine_Distance', -1),
        metrics_data.get('DDG_Embedding_Euclidean_Distance', -1),
        metrics_data.get('AST_VertexHistogram_Similarity', -1),
        metrics_data.get('AST_EdgeHistogram_Similarity', -1),
        metrics_data.get('AST_WeisfeilerLehman_Similarity', -1),
        metrics_data.get('AST_WeisfeilerLehmanOA_Similarity', -1),
        metrics_data.get('AST_NeighborhoodHash_Similarity', -1),
        metrics_data.get('AST_Propagation_Similarity', -1),
        metrics_data.get('AST_ShortestPath_Similarity', -1),
        metrics_data.get('AST_GraphletSampling_Similarity', -1),
        metrics_data.get('AST_PyramidMatch_Similarity', -1),
        metrics_data.get('CFG_VertexHistogram_Similarity', -1),
        metrics_data.get('CFG_EdgeHistogram_Similarity', -1),
        metrics_data.get('CFG_WeisfeilerLehman_Similarity', -1),
        metrics_data.get('CFG_WeisfeilerLehmanOA_Similarity', -1),
        metrics_data.get('CFG_NeighborhoodHash_Similarity', -1),
        metrics_data.get('CFG_Propagation_Similarity', -1),
        metrics_data.get('CFG_ShortestPath_Similarity', -1),
        metrics_data.get('CFG_GraphletSampling_Similarity', -1),
        metrics_data.get('CFG_PyramidMatch_Similarity', -1),
        metrics_data.get('DDG_VertexHistogram_Similarity', -1),
        metrics_data.get('DDG_EdgeHistogram_Similarity', -1),
        metrics_data.get('DDG_WeisfeilerLehman_Similarity', -1),
        metrics_data.get('DDG_WeisfeilerLehmanOA_Similarity', -1),
        metrics_data.get('DDG_NeighborhoodHash_Similarity', -1),
        metrics_data.get('DDG_Propagation_Similarity', -1),
        metrics_data.get('DDG_ShortestPath_Similarity', -1),
        metrics_data.get('DDG_GraphletSampling_Similarity', -1),
        metrics_data.get('DDG_PyramidMatch_Similarity', -1),
        metrics_data.get('Ref_AST_Graph', ''),
        metrics_data.get('Student_AST_Graph', ''),
        metrics_data.get('Ref_CFG_Graph', ''),
        metrics_data.get('Student_CFG_Graph', ''),
        metrics_data.get('Ref_DDG_Graph', ''),
        metrics_data.get('Student_DDG_Graph', '')
    ))

    conn.commit()
    return cur.lastrowid


def _ref_label(ref_num: str) -> str:
    """Display label for metrics: '' -> 'RefCode', '2' -> 'RefCode2'."""
    return 'RefCode' if ref_num == '' else f'RefCode{ref_num}'

def _format_ref_filename(ref_num: str, segment_num: str) -> str:
    """Pretty filename for warnings/logging."""
    prefix = 'RefCode' if ref_num == '' else f'RefCode{ref_num}'
    return f'{prefix}_segment_{segment_num}.txt'

def process_exam_directory(root_folder, conn, pl):
    """Processes the exam directory to calculate metrics and save to database,
    using per-(student,question) RefCode determined from the first segment.
    """

    for exam_name in os.listdir(root_folder):
        exam_path = os.path.join(root_folder, exam_name)
        if not os.path.isdir(exam_path):
            continue

        for question in os.listdir(exam_path):
            question_path = os.path.join(exam_path, question)
            if not os.path.isdir(question_path):
                continue

            print(question_path)
            student_question_refcode_map = {}


            ref_files = {}
            for root_dir, _, files in os.walk(question_path):
                for fname in files:
                    m = REF_RX.match(fname)
                    if not m:
                        continue
                    raw_ref = m.group(1) or ''
                    raw_seg = m.group(2) or ''
                    seg_match = re.search(r'(\d+)', raw_seg)
                    if not seg_match:
                        continue
                    seg_key = seg_match.group(1)
                    ref_num_key = ''
                    if raw_ref:
                        num_match = re.search(r'(\d+)', raw_ref)
                        if num_match:
                            ref_num_key = num_match.group(1)
                        else:
                            ref_num_key = raw_ref
                    ref_files[(ref_num_key, seg_key)] = os.path.join(root_dir, fname)

            if not ref_files:
                print(f"No reference files found in {question_path}")
                continue

            # --- Step 1: Build metrics for each reference file discovered
            ref_data = {}
            for (ref_num, segment_num), ref_file in ref_files.items():
                with open(ref_file, 'r', encoding='utf-8') as f:
                    reference_code = f.read().strip().lower()

                builderR = ASTBuilder(reference_code.splitlines(), pl)
                builderR.build_ast()
                cfg_builderR = CFGBuilder(reference_code, pl)
                ddg_builderR = DDGBuilder(reference_code, pl)
                reference_metrics = calculate_basic_metrics(reference_code, pl)

                ref_data[(ref_num, segment_num)] = {
                    'builderR': builderR,
                    'cfgR': cfg_builderR,
                    'ddgR': ddg_builderR,
                    'reference_metrics': reference_metrics,
                    'ast_depthR': builderR.calculate_depth(),
                    'ast_widthR': builderR.calculate_width(),
                    'ast_nodes_countR': builderR.count_nodes(),
                    'ast_edge_countR': builderR.count_edges(),
                    'Ref_AST_Graph': builderR.ast_to_text(),
                    'Ref_AST_Embedding': calculate_graph_embedding(builderR.ast_to_text()),
                    'cfg_depthR': cfg_builderR.calculate_depth(),
                    'cfg_widthR': cfg_builderR.calculate_width(),
                    'cfg_node_countR': cfg_builderR.count_nodes(),
                    'cfg_edge_countR': cfg_builderR.count_edges(),
                    'Ref_CFG_Graph': cfg_builderR.cfg_to_text(),
                    'Ref_CFG_Embedding': calculate_graph_embedding(cfg_builderR.cfg_to_text()),
                    'ddg_depthR': ddg_builderR.calculate_depth(),
                    'ddg_widthR': ddg_builderR.calculate_width(),
                    'ddg_node_countR': ddg_builderR.count_nodes(),
                    'ddg_edge_countR': ddg_builderR.count_edges(),
                    'ddg_var_countR': ddg_builderR.count_variables(),
                    'Ref_DDG_Graph': ddg_builderR.ddg_to_text(),
                    'Ref_DDG_Embedding': calculate_graph_embedding(ddg_builderR.ddg_to_text()),
                    'ref_file': os.path.basename(ref_file)
                }

            # --- Step 2: Determine RefCode per (student, question) from the FIRST segment only
            question_files = [f for f in os.listdir(question_path)
                              if f.endswith('.txt') and not REF_RX.match(f)]
            first_segments = {}

            for fname in question_files:
                student_id, segment_id = extract_details_from_filename(fname)
                seg_match = re.search(r'(\d+)', segment_id)
                if not seg_match:
                    continue
                seg_num = int(seg_match.group(1))
                key = (student_id, exam_name)

                if key not in first_segments or seg_num < first_segments[key][0]:
                    first_segments[key] = (seg_num, fname)

            for key, (seg_num, fname) in first_segments.items():
                file_path = os.path.join(question_path, fname)
                with open(file_path, 'r', encoding='utf-8') as f:
                    first_seg_code = f.read()
                hint = STUDENT_REF_HINT_RX.search(first_seg_code or '')
                ref_label = hint.group(1) if hint else 'RefCode'
                num_match = re.search(r'(\d+)', ref_label)
                ref_num_key = num_match.group(1) if num_match else ''
                student_question_refcode_map[key] = (ref_label, ref_num_key)

            # --- Step 3: Process all student files using chosen RefCode label + segment number
            for fname in question_files:
                file_path = os.path.join(question_path, fname)
                student_id, segment_id = extract_details_from_filename(fname)
                seg_match = re.search(r'(\d+)', segment_id)
                if not seg_match:
                    print(f"Warning: Could not extract segment number from {fname}")
                    continue
                segment_num_key = seg_match.group(1)

                with open(file_path, 'r', encoding='utf-8') as sf:
                    student_code = sf.read().strip().lower()


                key = (student_id, exam_name)
                ref_label, ref_num_key = student_question_refcode_map.get(key, ('RefCode', ''))



                preferred_ref_key = (ref_num_key, segment_num_key)
                chosen_ref_key = None
                chosen_label_for_report = ref_label

                if preferred_ref_key in ref_data:
                    chosen_ref_key = preferred_ref_key
                else:
                    default_key = ('', segment_num_key)
                    if default_key in ref_data:
                        chosen_ref_key = default_key
                        chosen_label_for_report = 'RefCode'
                    else:
                        found = None
                        for (rnum, seg), info in ref_data.items():
                            if seg == segment_num_key:
                                found = (rnum, seg)
                                break
                        if found:
                            chosen_ref_key = found
                            chosen_label_for_report = 'RefCode' + (found[0] if found[0] else '')
                        else:
                            expected_name = _format_ref_filename(ref_num_key, segment_num_key)
                            print(f"Warning: {expected_name} not found for {fname} in {question_path}")
                            continue

                ref_info = ref_data[chosen_ref_key]
                ref_file_basename = os.path.basename(ref_files[chosen_ref_key])

                metrics = calculate_metrics(
                    student_code,
                    ref_info['builderR'],
                    ref_info['cfgR'],
                    ref_info['ddgR'],
                    pl
                )

                exam = os.path.basename(os.path.normpath(root_folder))

                student_ast_graph = metrics.pop('AST_Graph')
                student_cfg_graph = metrics.pop('CFG_Graph')
                student_ddg_graph = metrics.pop('DDG_Graph')

                student_ast_embedding = metrics.pop('Student_AST_Embedding')
                student_cfg_embedding = metrics.pop('Student_CFG_Embedding')
                student_ddg_embedding = metrics.pop('Student_DDG_Embedding')


                combined_metrics = {
                    'PL': pl,
                    'Exam_Name': exam,
                    'File_Name': fname,
                    'Student_ID': student_id,
                    'Question_ID': exam_name,
                    'Segment_ID': segment_id,
                    'Ref_File': ref_file_basename,
                    'Ref_ELOC': ref_info['reference_metrics']['ELOC'],
                    'Ref_CC': ref_info['reference_metrics']['CC'],
                    'Ref_LLOC': ref_info['reference_metrics']['LLOC'],
                    'Ref_Operands_Operators': ref_info['reference_metrics']['Operands_Operators'],
                    'Ref_AST_Tree_Depth': ref_info['ast_depthR'],
                    'Ref_AST_Tree_Width': ref_info['ast_widthR'],
                    'Ref_AST_Node_Count': ref_info['ast_nodes_countR'],
                    'Ref_AST_Edge_Count': ref_info['ast_edge_countR'],
                    'Ref_AST_Embedding': ref_info['Ref_AST_Embedding'],
                    'Student_AST_Embedding': student_ast_embedding,
                    'Ref_CFG_Tree_Depth': ref_info['cfg_depthR'],
                    'Ref_CFG_Tree_Width': ref_info['cfg_widthR'],
                    'Ref_CFG_Node_Count': ref_info['cfg_node_countR'],
                    'Ref_CFG_Edge_Count': ref_info['cfg_edge_countR'],
                    'Ref_CFG_Embedding': ref_info['Ref_CFG_Embedding'],
                    'Student_CFG_Embedding': student_cfg_embedding,
                    'Ref_DDG_Tree_Depth': ref_info['ddg_depthR'],
                    'Ref_DDG_Tree_Width': ref_info['ddg_widthR'],
                    'Ref_DDG_Node_Count': ref_info['ddg_node_countR'],
                    'Ref_DDG_Edge_Count': ref_info['ddg_edge_countR'],
                    'Ref_DDG_Var_Count': ref_info['ddg_var_countR'],
                    'Ref_DDG_Embedding': ref_info['Ref_DDG_Embedding'],
                    'Student_DDG_Embedding': student_ddg_embedding,
                    'Ref_AST_Graph': ref_info['Ref_AST_Graph'],
                    'Ref_CFG_Graph': ref_info['Ref_CFG_Graph'],
                    'Ref_DDG_Graph': ref_info['Ref_DDG_Graph'],
                    'Student_AST_Graph': student_ast_graph,
                    'Student_CFG_Graph': student_cfg_graph,
                    'Student_DDG_Graph': student_ddg_graph,
                    **metrics,
                }

                insert_metrics(conn, combined_metrics)


if __name__ == '__main__':
    root_folder = input("Enter the exam path: ")
    pl = input("Enter the programming language (Java/C++): ")
    exam = os.path.basename(os.path.normpath(root_folder))
    timestamp = datetime.now().strftime("%Y%m%d")
    parent_dir = os.path.dirname(os.path.normpath(root_folder))
    database = os.path.join(parent_dir, f"CAGE_DATASET_20251001.db")

    conn = create_connection(database)

    if conn is not None:
        create_table(conn)
        process_exam_directory(root_folder, conn, pl)
        conn.close()
        print(f"Data has been saved to the SQLite database: {database}")
    else:
        print("Error! cannot create the database connection.")

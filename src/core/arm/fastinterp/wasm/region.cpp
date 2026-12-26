// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include "core/arm/fastinterp/wasm/region.h"

namespace Core::FastInterp::Wasm {

void Region::Structure() {
    bool dropped;
    do {
        dropped = false;
        Visit();
        ComputeDominators();
        for (int i = 0; i < static_cast<int>(nodes.size()); i++) {
            Node& node = nodes[i];
            if (node.order < 0) {
                continue;
            }
            for (int* target : {&node.branch, &node.next}) {
                if (*target >= 0 && nodes[*target].order <= node.order && !Dominates(*target, i)) {
                    *target = -1;
                    dropped = true;
                }
            }
        }
    } while (dropped);

    std::vector<int> forward(nodes.size());
    for (const Node& node : nodes) {
        if (node.order < 0) {
            continue;
        }
        for (const int target : {node.branch, node.next}) {
            if (target < 0) {
                continue;
            }
            if (nodes[target].order <= node.order) {
                nodes[target].loop = true;
            } else if (++forward[target] > 1) {
                nodes[target].merge = true;
            }
        }
    }
}

// Numbers the nodes in reverse postorder
void Region::Visit() {
    std::vector<int> postorder;
    std::vector<bool> seen(nodes.size());
    // node, targets already visited
    std::vector<std::pair<int, int>> path{{0, 0}};
    seen[0] = true;
    while (!path.empty()) {
        auto& [index, visited] = path.back();
        if (visited == 2) {
            postorder.push_back(index);
            path.pop_back();
            continue;
        }
        const int target = visited++ == 0 ? nodes[index].branch : nodes[index].next;
        if (target >= 0 && !seen[target]) {
            seen[target] = true;
            path.push_back({target, 0});
        }
    }
    for (Node& node : nodes) {
        node.order = -1;
    }
    for (std::size_t i = 0; i < postorder.size(); i++) {
        nodes[postorder[i]].order = static_cast<int>(postorder.size() - 1 - i);
    }
}

void Region::ComputeDominators() {
    std::vector<int> by_order(nodes.size(), -1);
    for (std::size_t i = 0; i < nodes.size(); i++) {
        nodes[i].dominator = -1;
        if (nodes[i].order >= 0) {
            by_order[nodes[i].order] = static_cast<int>(i);
        }
    }
    nodes[0].dominator = 0;
    bool changed;
    do {
        changed = false;
        for (const int index : by_order) {
            if (index <= 0) {
                continue;
            }
            int common = -1;
            for (std::size_t i = 0; i < nodes.size(); i++) {
                const Node& from = nodes[i];
                if (from.dominator < 0 || (from.branch != index && from.next != index)) {
                    continue;
                }
                if (common < 0) {
                    common = static_cast<int>(i);
                    continue;
                }
                int other = static_cast<int>(i);
                while (common != other) {
                    while (nodes[common].order > nodes[other].order) {
                        common = nodes[common].dominator;
                    }
                    while (nodes[other].order > nodes[common].order) {
                        other = nodes[other].dominator;
                    }
                }
            }
            if (common != nodes[index].dominator) {
                nodes[index].dominator = common;
                changed = true;
            }
        }
    } while (changed);
}

bool Region::Dominates(int a, int b) const {
    while (nodes[b].order > nodes[a].order) {
        b = nodes[b].dominator;
    }
    return a == b;
}

void Region::FollowRegisters() {
    std::vector<int> by_order(nodes.size(), -1);
    for (std::size_t i = 0; i < nodes.size(); i++) {
        if (nodes[i].order >= 0) {
            by_order[nodes[i].order] = static_cast<int>(i);
        }
    }

    // What each block leaves in local variables goes to those that follow
    bool changed;
    do {
        changed = false;
        for (const int i : by_order) {
            if (i < 0) {
                continue;
            }
            const RegisterSet dirty = nodes[i].dirty | nodes[i].writes;
            for (const int target : {nodes[i].branch, nodes[i].next}) {
                if (target >= 0 && (dirty & ~nodes[target].dirty).any()) {
                    nodes[target].dirty |= dirty;
                    changed = true;
                }
            }
        }
    } while (changed);

    // Any block may be the last one to run, so what it leaves in local variables must be there to
    // be written to the state
    do {
        changed = false;
        for (auto it = by_order.rbegin(); it != by_order.rend(); ++it) {
            if (*it < 0) {
                continue;
            }
            Node& node = nodes[*it];
            RegisterSet live = node.dirty | node.writes;
            for (const int target : {node.branch, node.next}) {
                if (target >= 0) {
                    live |= nodes[target].live;
                }
            }
            live = (live & ~node.overwrites) | node.uses;
            if (node.left_early) {
                live |= node.dirty;
            }
            if (live != node.live) {
                node.live = live;
                changed = true;
            }
        }
    } while (changed);
}

} // namespace Core::FastInterp::Wasm

class Node:
    def __init__(self, data, parents=()):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents

    def __repr__(self):
        return f"Node(data={self.data:g}, grad={self.grad:g})"

    def __add__(self, other):
        if not isinstance(other, Node):
            other = Node(other)
        return Node(self.data + other.data, ((self, 1), (other, 1)))

    __radd__ = __add__

    def __mul__(self, other):
        if not isinstance(other, Node):
            other = Node(other)
        return Node(self.data * other.data, ((self, other.data), (other, self.data)))

    __rmul__ = __mul__

    def relu(self):
        return Node(max(0, self.data), ((self, float(self.data > 0)),))

    def backward(self):
        order = []
        visited = set()

        def visit(node):
            if node in visited:
                return
            visited.add(node)
            for parent, _ in node.parents:
                visit(parent)
            order.append(node)

        visit(self)
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            for parent, derivative in node.parents:
                parent.grad += node.grad * derivative

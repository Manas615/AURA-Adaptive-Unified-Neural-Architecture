def pareto_front(rows, objectives):
    """Rows are mappings; objectives map column to minimize(bool)."""
    front=[]
    for i,row in enumerate(rows):
        dominated=False
        for j,other in enumerate(rows):
            if i==j: continue
            no_worse=all((other[k] <= row[k] if minimize else other[k] >= row[k]) for k,minimize in objectives.items())
            better=any((other[k] < row[k] if minimize else other[k] > row[k]) for k,minimize in objectives.items())
            if no_worse and better: dominated=True;break
        if not dominated: front.append(row)
    return front

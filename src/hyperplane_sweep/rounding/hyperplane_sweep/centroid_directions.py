from ..geometry import cluster_sums,unit,tangent

def centroid_tangent(y,x,r,z,previous_improvement):
    if previous_improvement:
        s=cluster_sums(y,x)
        try:
            q=unit(unit(s[1])-unit(s[0])); v=q-(q@r)*r
            return unit(v)
        except ValueError: pass
    return tangent(r,z)

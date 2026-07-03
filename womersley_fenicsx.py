#------------------------------------------------------------------------
# Author: Erico Lopes de Souza 01/07/2026
# Université Paris Saclay / Universidade de Brasilia (UnB)
# FEniCSx simulation of Womersley flow in a hemi-equilateral
# triangular duct (30-60-90 right triangle).
# GOOD MORNING WORLD !!!
#------------------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpi4py import MPI
# print("MPI size:", MPI.COMM_WORLD.size, "rank:", MPI.COMM_WORLD.rank)
import gmsh
from dolfinx.io import gmsh as gmshio
from dolfinx import fem, mesh as dmesh
from dolfinx.fem.petsc import LinearProblem
from dolfinx.fem import (functionspace, Function, Constant,
                          form, assemble_scalar, locate_dofs_topological,
                          dirichletbc)
import ufl
from ufl import dx, grad, inner, TrialFunction, TestFunction, split
from basix.ufl import element as basix_element, mixed_element

# ── 1. Mesh ───────────────────────────────────────────────────────────────
gmsh.initialize()
gmsh.option.setNumber("General.Verbosity", 0)
gmsh.model.add("hemi_equilateral")
h = 0.010

print('h =', h)

pts = [
    gmsh.model.geo.addPoint(0.0, 0.0,            0.0, h),
    gmsh.model.geo.addPoint(1.0, 0.0,            0.0, h),
    gmsh.model.geo.addPoint(1.0, 1.0/np.sqrt(3), 0.0, h),
]
lines = [
    gmsh.model.geo.addLine(pts[0], pts[1]),
    gmsh.model.geo.addLine(pts[1], pts[2]),
    gmsh.model.geo.addLine(pts[2], pts[0]),
]
surf = gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop(lines)])
gmsh.model.geo.synchronize()

gmsh.model.addPhysicalGroup(2, [surf], tag=1)
gmsh.model.addPhysicalGroup(1, lines,  tag=2)

gmsh.model.mesh.generate(2)

domain, *_ = gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)
gmsh.finalize()

# ── 2. Mixed function space W = (wc, ws) ─────────────────────────────────
P2  = basix_element("Lagrange", domain.basix_cell(), 2)
W   = functionspace(domain, mixed_element([P2, P2]))

W0, _ = W.sub(0).collapse()
W1, _ = W.sub(1).collapse()

domain.topology.create_connectivity(domain.topology.dim - 1, domain.topology.dim)
boundary_facets = dmesh.locate_entities_boundary(
    domain, domain.topology.dim - 1,
    lambda x: np.ones(x.shape[1], dtype=bool)
)

dofs_0 = locate_dofs_topological((W.sub(0), W0), domain.topology.dim - 1, boundary_facets)
dofs_1 = locate_dofs_topological((W.sub(1), W1), domain.topology.dim - 1, boundary_facets)

bc0 = dirichletbc(Function(W0), dofs_0, W.sub(0))
bc1 = dirichletbc(Function(W1), dofs_1, W.sub(1))
bcs = [bc0, bc1]

# ── 3. Domain area ────────────────────────────────────────────────────────
A_area = assemble_scalar(form(Constant(domain, np.float64(1.0)) * dx))
print(f"Mesh area:  {A_area:.6f}   (analytical sqrt(3)/6 = {np.sqrt(3)/6:.6f})")

# ── 4. Womersley FEM solver ───────────────────────────────────────────────
def solve_womersley(alpha):
    uc, us = split(TrialFunction(W))
    vc, vs = split(TestFunction(W))
    a2 = np.float64(alpha**2)

    a = (inner(grad(uc), grad(vc)) + a2 * us * vc +
         inner(grad(us), grad(vs)) - a2 * uc * vs) * dx
    L = Constant(domain, np.float64(1.0)) * vc * dx

    prob = LinearProblem(a, L, bcs=bcs,
                         petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
                         petsc_options_prefix="womersley_")
    wh = prob.solve()
    wh.x.scatter_forward()
    wc_h = Function(W0);  wc_h.interpolate(wh.sub(0));  wc_h.x.scatter_forward()
    ws_h = Function(W1);  ws_h.interpolate(wh.sub(1));  ws_h.x.scatter_forward()
    return wc_h, ws_h

def mean_val(f):
    return assemble_scalar(form(f * dx)) / A_area

# ── 5. Analytical solution ────────────────────────────────────────────────
def analytical_wbar(alpha, N=40):
    A_an = np.sqrt(3) / 6
    I2   = np.sqrt(3) / 8
    wc = ws = 0.0
    for m in range(1, N + 1):
        for n in range(1, N + 1):
            lmn = 4*np.pi**2/3 * (3*m**2 + 3*m*n + n**2)
            t1  = (1 - (-1)**m)     / (m       * (3*m + 2*n))
            t2  = (1 - (-1)**n)     / (n       * (2*m +   n))
            t3  = (1 - (-1)**(m+n)) / ((m + n) * (3*m +   n))
            Imn = np.sqrt(3) / np.pi**2 * (t1 + t2 - t3)
            if Imn == 0.0:
                continue
            fac = Imn**2 / I2
            den = lmn**2 + alpha**4
            wc += lmn      / den * fac
            ws += alpha**2 / den * fac
    return wc / A_an, ws / A_an

# ── 6. Validation sweep ───────────────────────────────────────────────────
alphas = np.linspace(0.0, 100.0, 50)
wa_fem = np.empty(len(alphas))
th_fem = np.empty(len(alphas))
wa_ana = np.empty(len(alphas))
th_ana = np.empty(len(alphas))

print("\nRunning sweep (FEM + analytical)...")
for i, alpha in enumerate(alphas):
    wc_h, ws_h = solve_womersley(alpha)
    wc_m, ws_m = mean_val(wc_h), mean_val(ws_h)
    wa_fem[i]  = np.hypot(wc_m, ws_m)
    th_fem[i]  = -np.arctan2(ws_m, wc_m)

    wc_a, ws_a = analytical_wbar(alpha)
    wa_ana[i]  = np.hypot(wc_a, ws_a)
    th_ana[i]  = -np.arctan2(ws_a, wc_a)

    print(f"  alpha={alpha:6.1f}  w_a: FEM={wa_fem[i]:.5f}  Ana={wa_ana[i]:.5f}  "
          f"theta: FEM={th_fem[i]:.4f}  Ana={th_ana[i]:.4f}")

# ── 7. Export to txt ──────────────────────────────────────────────────────
np.savetxt("wa_barra_comparison.txt",
           np.column_stack([alphas, wa_ana, wa_fem]),
           header="alpha   wa_analytical   wa_FEM",
           fmt="%.8f")
print("Saved: wa_barra_comparison.txt")

np.savetxt("theta_barra_comparison.txt",
           np.column_stack([alphas, th_ana, th_fem]),
           header="alpha   theta_analytical   theta_FEM",
           fmt="%.8f")
print("Saved: theta_barra_comparison.txt")

# ── 8. P1 space and triangulation ─────────────────────────────────────────
P1 = basix_element("Lagrange", domain.basix_cell(), 1)
V1 = functionspace(domain, P1)

dof_coords = V1.tabulate_dof_coordinates()[:, :2]
n_cells    = domain.topology.index_map(2).size_local
cells      = np.array([V1.dofmap.cell_dofs(i) for i in range(n_cells)])
triang     = mtri.Triangulation(dof_coords[:, 0], dof_coords[:, 1], triangles=cells)

tri_x = [0.0, 1.0, 1.0, 0.0]
tri_y = [0.0, 0.0, 1.0/np.sqrt(3), 0.0]
# ── 9. Spatial sweep: wa_max and th_min vs alpha ──────────────────────────
alphas_sweep  = np.arange(0.0, 20.5, 0.5)
wa_max_sweep  = np.empty(len(alphas_sweep))
th_min_sweep  = np.empty(len(alphas_sweep))

print("\nSpatial sweep: wa_max and th_min vs alpha...")
for i, alpha in enumerate(alphas_sweep):
    wc_s, ws_s = solve_womersley(alpha)
    wc_p = Function(V1);  wc_p.interpolate(wc_s)
    ws_p = Function(V1);  ws_p.interpolate(ws_s)
    wa_s = np.hypot(wc_p.x.array, ws_p.x.array)
    th_s = np.where(wa_s > 1e-10, -np.arctan2(ws_p.x.array, wc_p.x.array), 0.0)
    wa_max_sweep[i] = wa_s.max()
    th_min_sweep[i] = th_s.min()
    print(f"  alpha={alpha:4.1f}  wa_max={wa_max_sweep[i]:.6f}  th_min={th_min_sweep[i]:.6f} rad")

np.savetxt("wa_max_vs_alpha.txt",
           np.column_stack([alphas_sweep, wa_max_sweep]),
           header="alpha   wa_max",
           fmt="%.8f")
print("Saved: wa_max_vs_alpha.txt")

np.savetxt("th_min_vs_alpha.txt",
           np.column_stack([alphas_sweep, th_min_sweep]),
           header="alpha   th_min_rad",
           fmt="%.8f")
print("Saved: th_min_vs_alpha.txt")

# ── 9. Iso-amplitude and iso-theta lines ──────────────────────────────────
alphas_iso = [5.0, 20.0]
fractions  = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

# Pre-compute fields once for both alphas
fields_iso = {}
for alpha in alphas_iso:
    print(f"\nComputing field for alpha={alpha}...")
    wc_s, ws_s = solve_womersley(alpha)
    wc_s_p1 = Function(V1);  wc_s_p1.interpolate(wc_s)
    ws_s_p1 = Function(V1);  ws_s_p1.interpolate(ws_s)
    wa_s = np.hypot(wc_s_p1.x.array, ws_s_p1.x.array)
    th_s = np.where(wa_s > 1e-10,
                    -np.arctan2(ws_s_p1.x.array, wc_s_p1.x.array), 0.0)
    fields_iso[alpha] = (wa_s, th_s)
    print(f"  wa_max = {wa_s.max():.6f},  th_min = {th_s.min():.6f}")
# ── 9a. Iso-amplitude ─────────────────────────────────────────────────────
from matplotlib.lines import Line2D

fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
for ax, alpha in zip(axes, alphas_iso):
    wa_s, _ = fields_iso[alpha]
    levels_wa = np.sort(fractions * wa_s.max())

    ax.set_facecolor("white")
    ax.tricontour(triang, wa_s, levels=levels_wa, colors="black", linewidths=0.8)
    ax.plot(tri_x, tri_y, "k-", lw=1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(rf"Iso-amplitude — $\alpha = {int(alpha)}$", fontsize=13)

    legend_handles = [Line2D([0], [0], color="black", lw=0.8,
                             label=f"{int(round(p * 100))}% of $w_{{a,\mathrm{{max}}}}$")
                      for p in fractions]
    ax.legend(handles=legend_handles, fontsize=7, loc="upper left")

plt.tight_layout()
plt.savefig("iso_amplitude_lines.png", dpi=150, bbox_inches="tight", facecolor="white")
print("\nSaved: iso_amplitude_lines.png")

# ── 9b. Iso-theta ─────────────────────────────────────────────────────────


fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
for ax, alpha in zip(axes, alphas_iso):
    _, th_s = fields_iso[alpha]
    th_min    = th_s.min()
    levels_th = np.sort(fractions * th_min)

    ax.set_facecolor("white")
    ax.tricontour(triang, th_s, levels=levels_th, colors="black", linewidths=0.8)
    ax.plot(tri_x, tri_y, "k-", lw=1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(rf"Iso-$\theta$ — $\alpha = {int(alpha)}$", fontsize=13)

    legend_handles = [Line2D([0], [0], color="black", lw=0.8,
                             label=f"{int(round(p * 100))}% of $\\theta_{{\\mathrm{{min}}}}$")
                      for p in fractions]
    ax.legend(handles=legend_handles, fontsize=7, loc="upper left")

plt.tight_layout()
plt.savefig("iso_theta_lines.png", dpi=150, bbox_inches="tight", facecolor="white")
print("Saved: iso_theta_lines.png")
# ── 10. Velocity field visualization ─────────────────────────────────────
alpha_show = 5.0
print(f"\nComputing velocity field for alpha = {alpha_show} ...")
wc_f, ws_f = solve_womersley(alpha_show)

wc_p1 = Function(V1);  wc_p1.interpolate(wc_f)
ws_p1 = Function(V1);  ws_p1.interpolate(ws_f)

wa_nodes = np.hypot(wc_p1.x.array, ws_p1.x.array)
th_nodes = np.where(wa_nodes > 1e-10,
                    -np.arctan2(ws_p1.x.array, wc_p1.x.array), 0.0)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(f"Womersley flow — hemi-equilateral triangle,  alpha = {alpha_show}", fontsize=13)

im0 = axes[0].tripcolor(triang, wa_nodes, cmap="gray", shading="gouraud")
plt.colorbar(im0, ax=axes[0], label="$w_a$")
axes[0].tricontour(triang, wa_nodes, levels=8, colors="white", linewidths=0.5)
axes[0].set_title("Velocity amplitude $w_a(x,y)$")
axes[0].set_xlabel("x");  axes[0].set_ylabel("y");  axes[0].set_aspect("equal")

im1 = axes[1].tripcolor(triang, th_nodes / (np.pi/2), cmap="gray_r", shading="gouraud")
plt.colorbar(im1, ax=axes[1], label=r"$\theta\,/\,(\pi/2)$")
axes[1].set_title(r"Phase angle $\theta(x,y)$")
axes[1].set_xlabel("x");  axes[1].set_ylabel("y");  axes[1].set_aspect("equal")

plt.tight_layout()
plt.savefig("velocity_field.png", dpi=150)
print("Saved: velocity_field.png")

# ── 11. Validation plots ──────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Womersley flow — validation: FEM vs analytical series", fontsize=13)

ax1.plot(alphas, wa_ana, "k-", lw=2, label="Analytical (series)")
ax1.plot(alphas, wa_fem, "bo", ms=5, label="FEM (FEniCSx)")
ax1.set_xlabel(r"$\alpha$");  ax1.set_ylabel(r"$\bar{w}_a$")
ax1.set_title("Mean velocity amplitude")
ax1.legend();  ax1.grid(True, linestyle="--", alpha=0.6)

ax2.plot(alphas, th_ana / (np.pi/2), "k-", lw=2, label="Analytical (series)")
ax2.plot(alphas, th_fem / (np.pi/2), "ro", ms=5, label="FEM (FEniCSx)")
ax2.axhline(-1.0, color="gray", ls="--", lw=0.8, label=r"$-1$ limit")
ax2.set_xlabel(r"$\alpha$");  ax2.set_ylabel(r"$\bar{\theta}\,/\,(\pi/2)$")
ax2.set_title("Mean phase angle")
ax2.legend();  ax2.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("womersley_validation_fem.png", dpi=150)
print("Saved: womersley_validation_fem.png")

plt.show()

print("\nDone.")
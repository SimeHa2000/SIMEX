#include "Euler.H"

amrex::GpuArray<amrex::Real, NUM_COMP> ConsToPrim(const amrex::Array4<const amrex::Real> &cons, amrex::Real Gamma, int i, int j, int k){
    
    amrex::GpuArray<amrex::Real, NUM_COMP> prims;
    
    // density
    prims[0] = cons(i, j, k, 0);

    AMREX_D_TERM(prims[1] = cons(i, j, k, 1) / cons(i, j, k, 0);
                 , prims[2] = cons(i, j, k, 2) / cons(i, j, k, 0);
                 , prims[3] = cons(i, j, k, 3) / cons(i, j, k, 0);)
    
    // get u square 
    amrex::Real uSquared = AMREX_D_TERM(prims[1] * prims[1],
                               +prims[2] * prims[2],
                               +prims[3] * prims[3]);
    // pressure
    prims[1 + AMREX_SPACEDIM] = (Gamma - 1) * (cons(i, j, k, 1 + AMREX_SPACEDIM) - 0.5 * cons(i, j, k, 0) * uSquared);
    
}


template <int dir>
amrex::GpuArray<Real, NUM_STATE> getEulerFlux(amrex::Array4<amrex::Real> &cons, Real Gamma, int i, int j, int k){
    
    amrex::GpuArray<Real, NUM_STATE> flux;
    
    const Real rho = cons(i, j, k, 0);
    const Real mom = cons(i, j, k, 1 + dir);
    const Real E = cons(i, j, k, 1 + SPACE_DIM);

    const Real p = (Gamma - 1) * (E - 0.5 * mom * mom / rho);

    AMREX_D_TERM(flux[1] = mom + ;
                 flux[2] = mom * u + p;
                 flux[3] = (E + p) * u;)

    return flux;

}
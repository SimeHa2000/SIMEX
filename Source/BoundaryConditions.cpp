#include <AMReX_MultiFab.H>
#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParmParse.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_Extension.H>
#include <AMReX_Math.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>

void ApplyDirichletBC_2D(amrex::MultiFab& mf, const amrex::Geometry& geom, amrex::Real bc_value)
{
    const amrex::Box& domain_box = geom.Domain();
    const int ncomp = mf.nComp();


    // for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    // {
    //     const amrex::Box& gbx = amrex::grow(mfi.validbox(), mf.nGrow()); // full box including ghost cells
    //     auto const& fab = mf.array(mfi);

    //     ParallelFor(gbx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
    //     {
    //         amrex::IntVect iv(AMREX_D_DECL(i,j,k));

    //         if (!domain_box.contains(iv)) {
    //             fab(i,j,n) = bc_value;
    //         }
    //     });
    // }


    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        const auto& arr = mf.array(mfi);

        const amrex::Box& domain = geom.Domain();

        amrex::ParallelFor(mf[mfi].box(), [=] AMREX_GPU_DEVICE(int i, int j, int k) 
        {
            // only setting cells on the boundary and not inside the domain
            for (int n = 0; n < ncomp; ++n) 
            {
                if (!domain.contains(amrex::IntVect(AMREX_D_DECL(i,j,k)))) 
                {
                    arr(i,j,k,n) = bc_value;
                }
            }
        });
    }
}


void ApplyGreshoBC_2D(amrex::MultiFab& mf, const amrex::Geometry& geom, amrex::Real Gamma)
{
    const amrex::Box& domain_box = geom.Domain();

    amrex::Real rho = 1.0;
    amrex::Real M; // Mach number

    amrex::ParmParse pp("init");
    pp.get("rho", rho);
    pp.get("MachNumber", M);

    amrex::Real p_0 = rho/(Gamma * M * M);

    amrex::Real pressure = p_0 - 2.0 + 4.0*log(2.0);
    amrex::Real E = pressure / (Gamma - 1.0);

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        const auto& arr = mf.array(mfi);

        const amrex::Box& domain = geom.Domain();

        amrex::ParallelFor(mf[mfi].box(), [=] AMREX_GPU_DEVICE(int i, int j, int k) 
        {
            // only setting cells on the boundary and not inside the domain
            if (!domain.contains(amrex::IntVect(AMREX_D_DECL(i,j,k)))) 
                {
                    arr(i,j,k,0) = 1.0;
                    arr(i,j,k,1) = 0.0;
                    arr(i,j,k,2) = 0.0;
                    arr(i,j,k,3) = E;
                }
            
        });
    }
}

void ApplyGreshoBC_Picard(amrex::MultiFab& mf, const amrex::Geometry& geom, amrex::Real Gamma)
{
    const amrex::Box& domain_box = geom.Domain();

    amrex::Real rho = 1.0;
    amrex::Real M; // Mach number

    amrex::ParmParse pp("init");
    pp.get("rho", rho);
    pp.get("MachNumber", M);

    amrex::Real p_0 = rho/(Gamma * M * M);

    amrex::Real pressure = p_0 - 2.0 + 4.0*log(2.0);
    amrex::Real e = pressure / (Gamma - 1.0);
    amrex::Real enthalpy = pressure + e; // Enthalpy

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        const auto& arr = mf.array(mfi);

        const amrex::Box& domain = geom.Domain();

        amrex::ParallelFor(mf[mfi].box(), [=] AMREX_GPU_DEVICE(int i, int j, int k) 
        {
            // only setting cells on the boundary and not inside the domain
            if (!domain.contains(amrex::IntVect(AMREX_D_DECL(i,j,k)))) 
                {
                    arr(i,j,k,0) = pressure;
                    arr(i,j,k,1) = 0.0;
                    arr(i,j,k,2) = 0.0;
                    arr(i,j,k,3) = 0.0;
                    arr(i,j,k,4) = enthalpy; // Enthalpy
                }
            
        });
    }
}


#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>
#include <cmath>

#include "AmrLevelAdv.H"
#include "Prob.H"
#include "System/Euler.H"

/**
 * Initialize Data on Multifab for 1D Riemann problems
 *
 * \param S_tmp Pointer to Multifab where data is to be initialized.
 * \param geom Pointer to Multifab's geometry data.
 *
 */

using namespace amrex;

void initdata(MultiFab& S_tmp, const Geometry& geom, Real Gamma){

    const GpuArray<Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();
    const GpuArray<Real, AMREX_SPACEDIM> prob_lo = geom.ProbLoArray();
    const GpuArray<Real, AMREX_SPACEDIM> prob_hi = geom.ProbHiArray();

    // TL - top left 
    // TR - top right
    // BL - bottom left
    // BR - bottom right
    Real rhoTL, uTL, vTL, pTL, rhoTR, uTR, vTR, pTR, rhoBL, uBL, vBL, pBL, rhoBR, uBR, vBR, pBR, axPosX, axPosY;
    
        ParmParse pp("init");
        pp.get("axPosX", axPosX);
        pp.get("axPosY", axPosY);

        pp.get("rhoTL", rhoTL);
        pp.get("uTL", uTL);
        pp.get("vTL", vTL);
        pp.get("pTL", pTL);

        pp.get("rhoTR", rhoTR);
        pp.get("uTR", uTR);
        pp.get("vTR", vTR);
        pp.get("pTR", pTR);

        pp.get("rhoBL", rhoBL);
        pp.get("uBL", uBL);
        pp.get("vBL", vBL);
        pp.get("pBL", pBL);

        pp.get("rhoBR", rhoBR);
        pp.get("uBR", uBR);
        pp.get("vBR", vBR);
        pp.get("pBR", pBR);


        GpuArray<Real,  AmrLevelAdv::NUM_STATE> primsTL{ rhoTL,
            AMREX_D_DECL(uTL, vTL, 0),
            pTL };

        GpuArray<Real,  AmrLevelAdv::NUM_STATE> primsTR{ rhoTR,
            AMREX_D_DECL(uTR, vTR, 0),
            pTR };
        
        GpuArray<Real,  AmrLevelAdv::NUM_STATE> primsBL{ rhoBL,
            AMREX_D_DECL(uBL, vBL, 0),
            pBL };

        GpuArray<Real,  AmrLevelAdv::NUM_STATE> primsBR{ rhoBR,
            AMREX_D_DECL(uBR, vBR, 0),
            pBR };
        
        GpuArray<Real,  AmrLevelAdv::NUM_STATE> consTL = primsToCons(primsTL, Gamma);
        GpuArray<Real,  AmrLevelAdv::NUM_STATE> consTR = primsToCons(primsTR, Gamma);
        GpuArray<Real,  AmrLevelAdv::NUM_STATE> consBL = primsToCons(primsBL, Gamma);
        GpuArray<Real,  AmrLevelAdv::NUM_STATE> consBR = primsToCons(primsBR, Gamma);


    for (MFIter mfi(S_tmp); mfi.isValid(); ++mfi)
    {
        const Box& box = mfi.validbox();
        const Array4<Real>& consArr = S_tmp.array(mfi);

        ParallelFor(box, [=] ( int i, int j, int k) noexcept
        {
    
            Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
            Real y = prob_lo[1] + (j + Real(0.5)) * dx[1];
            
            for(int n = 0; n < AmrLevelAdv::NUM_STATE; ++n)
            {
                if (x <= axPosX && y <= axPosY)
                {
                    consArr(i,j,k,n) = consBL[n];
                }
                else if (x <= axPosX && y > axPosY)
                {
                    consArr(i,j,k,n) = consTL[n];
                }
                else if (x > axPosX && y <= axPosY)
                {
                    consArr(i,j,k,n) = consBR[n];
                }
                else if (x > axPosX && y > axPosY)
                {
                    consArr(i,j,k,n) = consTR[n];
                }
            }
        });
        
    }

}


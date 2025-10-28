#include "Viscous.H"

//default viscous parameters 
amrex::Real mu = 1.729e-5; // dynamic viscosity at T = 273K
amrex::Real kappa = 0.02364; // thermal conductivity at T = 273K
amrex::Real Pr = 0.7362; // Prandtl number for air at T = 273K
amrex::Real gasConstant = 287.05; // specific gas constant for air in J/(kg*K)
amrex::Real specificHeat = 1.0;//1006.0; // specific heat capacity at constant pressure for air in J/(kg*K) at 273K

void getViscousFlux(const amrex::MultiFab& Sborder,
                    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& viscFluxes, 
                    const amrex::GpuArray<amrex::Real, BL_SPACEDIM> dx, const amrex::Real Gamma)
{

amrex::ParmParse pp("prob");
pp.query("dynamicVist", mu);
 


if(AMREX_SPACEDIM == 1)
{  
    const int   ncomp     = Sborder.nComp();

    amrex::Real deltaX = dx[0];
    amrex::Real deltaY = dx[1];

    //amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> viscousFlux;

    for (amrex::MFIter mfi(Sborder); mfi.isValid(); ++mfi)
    {   
        const amrex::Box& bx = mfi.tilebox();
        const auto& consArr = Sborder.array(mfi);
        const auto& viscArr = viscFluxes[0].array(mfi);

        const amrex::Box& fluxBx = surroundingNodes(bx, 0);

        //fluxes in x-direction
        amrex::ParallelFor(fluxBx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            // Calculate fluxes in X-direction
            amrex::Real dudx = (consArr(i, j, k, 1)/consArr(i,j,k,0) - consArr(i-1, j, k, 1)/consArr(i-1,j,k,0)) / deltaX;
            
            // Calculate the viscous terms
            amrex::Real tau_xx = 2.0/3.0 * mu * (2.0 * dudx);

            //Calculate temperature gradient
            amrex::Real dTdx = (getTemperature(consArr, i, j, k, Gamma, gasConstant) - getTemperature(consArr, i-1, j, k, Gamma, gasConstant))/ deltaX;


            // compute flux in x direction
            viscArr(i,j,k,0) = 0.0; // Density flux
            viscArr(i,j,k,1) = -tau_xx; // X-momentum flux
            viscArr(i,j,k,2) = -(tau_xx * (consArr(i, j, k, 1)/consArr(i,j,k,0))) - kappa*dTdx; // Energy flux
        });
    }
}

//-------------------------------------------------------------------------------------

else if (AMREX_SPACEDIM == 2)
{
    //amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> viscousFlux_x, viscousFlux_y;
    const int   ncomp     = Sborder.nComp();


    for (amrex::MFIter mfi(Sborder); mfi.isValid(); ++mfi)
    {
        
        const amrex::Box& bx = mfi.tilebox();
        const amrex::Box& gbx = amrex::grow(bx, 1);

        amrex::GpuArray<amrex::Box, AMREX_SPACEDIM> nbx;

        for (int d = 0; d < AMREX_SPACEDIM; ++d)
        {
            nbx[d] = surroundingNodes(bx, d);
        }

        amrex::Real deltaX = dx[0];
        amrex::Real deltaY = dx[1];

        const auto& consArr = Sborder.array(mfi);
        const auto& viscFlux_x = viscFluxes[0].array(mfi);
        const auto& viscFlux_y = viscFluxes[1].array(mfi);

        //const amrex::Box& fluxBx = surroundingNodes(bx);


        amrex::ParallelFor(nbx[0], [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            // Calculate fluxes in X-direction
            amrex::Real dudx_x = (consArr(i, j, k, 1)/consArr(i,j,k,0) - consArr(i-1, j, k, 1)/consArr(i-1,j,k,0)) / deltaX;
            amrex::Real dudy_x = 0.5*((consArr(i-1, j+1, k, 1)/consArr(i-1,j+1,k,0) - consArr(i-1, j-1, k, 1)/consArr(i-1,j-1,k,0)) / (2.0 * deltaY)
                                        + (consArr(i, j+1, k, 1)/consArr(i,j+1,k,0) - consArr(i, j-1, k, 1)/consArr(i,j-1,k,0)) / (2.0 * deltaY));

            amrex::Real dvdx_x = (consArr(i, j, k, 2)/consArr(i,j,k,0) - consArr(i-1, j, k, 2)/consArr(i-1,j,k,0)) / deltaX;
            amrex::Real dvdy_x = 0.5*((consArr(i-1, j+1, k, 2)/consArr(i-1,j+1,k,0) - consArr(i-1, j-1, k, 2)/consArr(i-1,j-1,k,0)) / (2.0 * deltaY)
                                + (consArr(i, j+1, k, 2)/consArr(i,j+1,k,0) - consArr(i, j-1, k, 2)/consArr(i,j-1,k,0)) / (2.0 * deltaY));

            amrex::Real dTdx_x = (getTemperature(consArr, i, j, k, Gamma, gasConstant) - getTemperature(consArr, i-1, j, k, Gamma, gasConstant))/ deltaX;
            amrex::Real dTdy_x = 0.5*(getTemperature(consArr, i-1, j+1, k, Gamma, gasConstant) - getTemperature(consArr, i-1, j-1, k, Gamma, gasConstant)) / (2.0 * deltaY)
                                + 0.5*(getTemperature(consArr, i, j+1, k, Gamma, gasConstant) - getTemperature(consArr, i, j-1, k, Gamma, gasConstant)) / (2.0 * deltaY);

            // Calculate the viscous stress terms
            amrex::Real tau_xx_x = 2.0/3.0 * mu * (2.0 * dudx_x - dvdy_x);
            amrex::Real tau_xy_x = mu * (dudy_x + dvdx_x);

            amrex::Real phi_x = consArr(i,j,k,1)/consArr(i,j,k,0) * tau_xx_x + consArr(i,j,k,2)/consArr(i,j,k,0) * tau_xy_x;

            // compute flux in x direction
            viscFlux_x(i,j,k,0) = 0.0; // Density flux
            viscFlux_x(i,j,k,1) = -tau_xx_x; // X-momentum flux
            viscFlux_x(i,j,k,2) = -tau_xy_x; // Y-momentum flux
            viscFlux_x(i,j,k,3) = -(tau_xx_x * (consArr(i, j, k, 1)/consArr(i,j,k,0)) + tau_xy_x * (consArr(i, j, k, 2)/consArr(i,j,k,0))) - kappa*dTdx_x - phi_x; // Energy flux

        });

        amrex::ParallelFor(nbx[1], [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {

            // Calculate fluxes in Y-direction
            amrex::Real dudy_y = (consArr(i, j, k, 1)/consArr(i,j,k,0) - consArr(i, j-1, k, 1)/consArr(i-1,j,k,0)) / deltaY;
            amrex::Real dudx_y = 0.5*(consArr(i+1,j,k,1)/consArr(i+1,j,k,0) - consArr(i-1,j,k,1)/consArr(i-1,j,k,0) / (2.0 * deltaX)
                                    + consArr(i+1,j-1,k,1)/consArr(i+1,j-1,k,0) - consArr(i-1,j-1,k,1)/consArr(i-1,j-1,k,0) / (2.0 * deltaX));

            amrex::Real dvdx_y = (consArr(i, j, k, 2)/consArr(i,j,k,0) - consArr(i, j-1, k, 2)/consArr(i-1,j,k,0)) / deltaY;
            amrex::Real dvdy_y = 0.5*(consArr(i+1,j,k,2)/consArr(i+1,j,k,0) - consArr(i-1,j,k,2)/consArr(i-1,j,k,0) / (2.0 * deltaX)
                                    + consArr(i+1,j-1,k,2)/consArr(i+1,j-1,k,0) - consArr(i-1,j-1,k,2)/consArr(i-1,j-1,k,0) / (2.0 * deltaX));

            amrex::Real dTdx_y = (getTemperature(consArr, i, j, k, Gamma, gasConstant) - getTemperature(consArr, i, j-1, k, Gamma, gasConstant))/ deltaY;
            amrex::Real dTdy_y = 0.5*(getTemperature(consArr, i+1, j, k, Gamma, gasConstant) - getTemperature(consArr, i-1, j, k, Gamma, gasConstant)) / (2.0 * deltaX)
                                + 0.5*(getTemperature(consArr, i+1, j-1, k, Gamma, gasConstant) - getTemperature(consArr, i-1, j-1, k, Gamma, gasConstant)) / (2.0 * deltaX);

            // Calculate the viscous stress terms
            amrex::Real tau_yx_y = mu * (dudy_y + dvdx_y);
            amrex::Real tau_yy_y = 2.0/3.0 * mu * (2.0 * dvdy_y - dudx_y);

            amrex::Real phi_y = consArr(i,j,k,1)/consArr(i,j,k,0) * tau_yx_y + consArr(i,j,k,2)/consArr(i,j,k,0) * tau_yy_y;



            // compute flux in y direction
            viscFlux_y(i,j,k,0) = 0.0; // Density flux
            viscFlux_y(i,j,k,1) = -tau_yx_y; // X-momentum flux
            viscFlux_y(i,j,k,2) = -tau_yy_y; // Y-momentum flux
            viscFlux_y(i,j,k,3) = -(tau_yx_y * (consArr(i, j, k, 1)/consArr(i,j,k,0)) + tau_yy_y * (consArr(i, j, k, 2)/consArr(i,j,k,0))) - kappa*dTdy_y - phi_y; // Energy flux

        });
    }
}


//    amrex::ParallelFor(fluxBx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
//     {
//         // Calculate fluxes in X-direction
//         amrex::Real dudx_x = (consArr(i, j, k, 1)/consArr(i,j,k,0) - consArr(i-1, j, k, 1)/consArr(i-1,j,k,0)) / deltaX;
//         amrex::Real dudy_x = 0.5*((consArr(i-1, j+1, k, 1)/consArr(i-1,j+1,k,0) - consArr(i-1, j-1, k, 1)/consArr(i-1,j-1,k,0)) / (2.0 * deltaY)
//                                     + (consArr(i, j+1, k, 1)/consArr(i,j+1,k,0) - consArr(i, j-1, k, 1)/consArr(i,j-1,k,0)) / (2.0 * deltaY));

//         amrex::Real dvdx_x = (consArr(i, j, k, 2)/consArr(i,j,k,0) - consArr(i-1, j, k, 2)/consArr(i-1,j,k,0)) / deltaX;
//         amrex::Real dvdy_x = 0.5*((consArr(i-1, j+1, k, 2)/consArr(i-1,j+1,k,0) - consArr(i-1, j-1, k, 2)/consArr(i-1,j-1,k,0)) / (2.0 * deltaY)
//                             + (consArr(i, j+1, k, 2)/consArr(i,j+1,k,0) - consArr(i, j-1, k, 2)/consArr(i,j-1,k,0)) / (2.0 * deltaY));


//         amrex::Real dTdx_x = (getTemperature(consArr, i, j, k, Gamma, gasConstant) - getTemperature(consArr, i-1, j, k, Gamma, gasConstant))/ deltaX;
//         amrex::Real dTdy_x = 0.5*(getTemperature(consArr, i-1, j+1, k, Gamma, gasConstant) - getTemperature(consArr, i-1, j-1, k, Gamma, gasConstant)) / (2.0 * deltaY)
//                             + 0.5*(getTemperature(consArr, i, j+1, k, Gamma, gasConstant) - getTemperature(consArr, i, j-1, k, Gamma, gasConstant)) / (2.0 * deltaY);



//         // Calculate fluxes in Y-direction
//         amrex::Real dudy_y = (consArr(i, j, k, 1)/consArr(i,j,k,0) - consArr(i, j-1, k, 1)/consArr(i-1,j,k,0)) / deltaY;
//         amrex::Real dudx_y = 0.5*(consArr(i+1,j,k,1)/consArr(i+1,j,k,0) - consArr(i-1,j,k,1)/consArr(i-1,j,k,0) / (2.0 * deltaX)
//                                 + consArr(i+1,j-1,k,1)/consArr(i+1,j-1,k,0) - consArr(i-1,j-1,k,1)/consArr(i-1,j-1,k,0) / (2.0 * deltaX));

//         amrex::Real dvdx_y = (consArr(i, j, k, 2)/consArr(i,j,k,0) - consArr(i, j-1, k, 2)/consArr(i-1,j,k,0)) / deltaY;
//         amrex::Real dvdy_y = 0.5*(consArr(i+1,j,k,2)/consArr(i+1,j,k,0) - consArr(i-1,j,k,2)/consArr(i-1,j,k,0) / (2.0 * deltaX)
//                                 + consArr(i+1,j-1,k,2)/consArr(i+1,j-1,k,0) - consArr(i-1,j-1,k,2)/consArr(i-1,j-1,k,0) / (2.0 * deltaX));

//         amrex::Real dTdx_y = (getTemperature(consArr, i, j, k, Gamma, gasConstant) - getTemperature(consArr, i, j-1, k, Gamma, gasConstant))/ deltaY;
//         amrex::Real dTdy_y = 0.5*(getTemperature(consArr, i+1, j, k, Gamma, gasConstant) - getTemperature(consArr, i-1, j, k, Gamma, gasConstant)) / (2.0 * deltaX)
//                             + 0.5*(getTemperature(consArr, i+1, j-1, k, Gamma, gasConstant) - getTemperature(consArr, i-1, j-1, k, Gamma, gasConstant)) / (2.0 * deltaX);


//         // Calculate the viscous stress terms
//         amrex::Real tau_xx_x = 2.0/3.0 * mu * (2.0 * dudx_x - dvdy_x);
//         amrex::Real tau_xy_x = mu * (dudy_x + dvdx_x);

//         amrex::Real tau_yx_y = mu * (dudy_y + dvdx_y);
//         amrex::Real tau_yy_y = 2.0/3.0 * mu * (2.0 * dvdy_y - dudx_y);

//         // compute flux in x direction
//         viscFlux_x(i,j,k,0) = 0.0; // Density flux
//         viscFlux_x(i,j,k,1) = -tau_xx_x; // X-momentum flux
//         viscFlux_x(i,j,k,2) = -tau_xy_x; // Y-momentum flux
//         viscFlux_x(i,j,k,3) = -(tau_xx_x * (consArr(i, j, k, 1)/consArr(i,j,k,0)) + tau_xy_x * (consArr(i, j, k, 2)/consArr(i,j,k,0))) - kappa*dTdx_x; // Energy flux

//         // compute flux in y direction
//         viscFlux_y(i,j,k,0) = 0.0; // Density flux
//         viscFlux_y(i,j,k,1) = -tau_yx_y; // X-momentum flux
//         viscFlux_y(i,j,k,2) = -tau_yy_y; // Y-momentum flux
//         viscFlux_y(i,j,k,3) = -(tau_yx_y * (consArr(i, j, k, 1)/consArr(i,j,k,0)) + tau_yy_y * (consArr(i, j, k, 2)/consArr(i,j,k,0))) - kappa*dTdy_y; // Energy flux
//     });
// }

// #elif AMREX_SPACEDIM == 3
 
//     //TODO: Implement 3D viscous fluxes

//  #endif

}

amrex::Real getViscousDt(const amrex::MultiFab& Sborder, 
                          const amrex::GpuArray<amrex::Real, BL_SPACEDIM> dx, 
                          const amrex::Real Gamma)
{
    amrex::ParmParse pp("prob");
    pp.query("dynamicVist", mu);

    amrex::Real dt_est = 1e10; // Initialize to a large value
    amrex::Real velMax     = 0.0;
    amrex::Real viscMax    = 0.0;
    amrex::Real wave_speed = 0.0;
    amrex::Real visc_speed = 0.0;


    for (amrex::MFIter mfi(Sborder, true); mfi.isValid(); ++mfi)
    {

        const amrex::Box  &bx      = mfi.tilebox();
        const auto &consArr = Sborder.array(mfi);

        ParallelFor( bx,[=, &velMax, &wave_speed, &viscMax, &visc_speed] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> prims
                    = ConsToPrim(consArr, Gamma, i, j, k);

                amrex::Real soundSpeed
                    = std::sqrt(Gamma * prims[1 + AMREX_SPACEDIM] / consArr(i, j, k, 0));

                amrex::Real vMag = AMREX_D_TERM(
                    prims[1] * prims[1], +prims[2] * prims[2], +prims[3] * prims[3]);

                wave_speed = soundSpeed + std::fabs(std::sqrt(vMag)); 
                visc_speed = 2.0 * std::max(mu/consArr(i,j,k,0) , kappa/(consArr(i,j,k,0) * specificHeat));
                //visc_speed = std::max(4.0/3.0 * mu/consArr(i,j,k,0) , Gamma*mu / (Pr*consArr(i,j,k,0)));
        

                if (wave_speed > velMax)
                {
                    velMax = wave_speed;
                }

                if (visc_speed > viscMax)
                {
                    viscMax = visc_speed;
                }
            });
    }

    // Calculate the viscous dt based on the maximum wave speed
    for (int d = 0; d < AMREX_SPACEDIM; d++) 
    {
        dt_est = std::min(dx[d]/velMax , dx[d]*dx[d]/(2.0*viscMax));
        //dt_est = std::min(dt_est, std::min(dx[d]/velMax , dx[d]*dx[d]/(2.0*viscMax)));
        //dt_est = std::min(dt_est, dx[d]*dx[d]/(viscMax));
    }

    return dt_est;
}


// Using Dematte's formulation to apply viscous terms for IMEX methods
void getCornerGradients(const amrex::MultiFab& Sborder,
    amrex::GpuArray<amrex::MultiFab, AMREX_SPACEDIM>& cornerGradients, 
    const amrex::GpuArray<amrex::Real, BL_SPACEDIM> dx)
{

    
    for (amrex::MFIter mfi(Sborder); mfi.isValid(); ++mfi)
    {
        
        const amrex::Box& bx = mfi.tilebox();
        const amrex::Box& gbx = amrex::grow(bx, 1);

        amrex::GpuArray<amrex::Box, AMREX_SPACEDIM> nbx;
        for (int d = 0; d < AMREX_SPACEDIM; ++d)
        {
            nbx[d] = surroundingNodes(bx, d);
        }

        amrex::Real deltaX = dx[0];
        amrex::Real deltaY = dx[1];

        const auto& consArr = Sborder.array(mfi);
        const auto& cornerGradArr_x = cornerGradients[0].array(mfi);
        const auto& cornerGradArr_y = cornerGradients[1].array(mfi);


        amrex::ParallelFor(nbx[0], [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            amrex::Real Ugrad_xdir = (0.5/deltaX) * (consArr(i + 1, j, k, 1)/consArr(i+1,j,k,0) - consArr(i, j, k, 1)/consArr(i,j,k,0) + 
                            consArr(i + 1, j + 1, k, 1)/consArr(i+1,j+1,k,0) - consArr(i, j + 1, k, 1)/consArr(i,j+1,k,0));

            amrex::Real Vgrad_xdir = (0.5/deltaX) * (consArr(i + 1, j, k, 2)/consArr(i+1,j,k,0) - consArr(i, j, k, 2)/consArr(i,j,k,0) + 
                            consArr(i + 1, j + 1, k, 2)/consArr(i+1,j+1,k,0) - consArr(i, j + 1, k, 2)/consArr(i,j+1,k,0));

            cornerGradArr_x(i,j,k,0) = Ugrad_xdir;
            cornerGradArr_x(i,j,k,1) = Vgrad_xdir;


        });

        amrex::ParallelFor(nbx[1], [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            amrex::Real Ugrad_ydir = (0.5/deltaY) * (consArr(i, j + 1, k, 1)/consArr(i,j+1,k,0) - consArr(i, j, k, 1)/consArr(i,j,k,0) + 
                            consArr(i + 1, j + 1, k, 1)/consArr(i+1,j+1,k,0) - consArr(i + 1, j, k, 1)/consArr(i+1,j,k,0));

            amrex::Real Vgrad_ydir = (0.5/deltaY) * (consArr(i, j + 1, k, 2)/consArr(i,j+1,k,0) - consArr(i, j, k, 2)/consArr(i,j,k,0) + 
                            consArr(i + 1, j + 1, k, 2)/consArr(i+1,j+1,k,0) - consArr(i + 1, j, k, 2)/consArr(i+1,j,k,0));

            cornerGradArr_y(i,j,k,0) = Ugrad_ydir;
            cornerGradArr_y(i,j,k,1) = Vgrad_ydir;
        });
        

    }
}

void getViscousTerms(const amrex::MultiFab& Sborder, const amrex::MultiFab &expSborder,
    amrex::MultiFab& viscousTerms, const amrex::GpuArray<amrex::Real, BL_SPACEDIM> dx, 
    const amrex::DistributionMapping &dmap)
{
    amrex::GpuArray<amrex::MultiFab, AMREX_SPACEDIM> cornerGradients;

    for (int j = 0; j < AMREX_SPACEDIM; j++)
    {
      amrex::BoxArray ba = Sborder.boxArray();
      ba.surroundingNodes(j);
      cornerGradients[j].define(ba, dmap, AMREX_SPACEDIM, 0);

    }

    getCornerGradients(expSborder, cornerGradients, dx);

    for (amrex::MFIter mfi(Sborder); mfi.isValid(); ++mfi)
      {
        const amrex::Box& bx = mfi.tilebox();
        
        const auto& consArr = expSborder.array(mfi);
        const auto& cornerGradArr_x = cornerGradients[0].array(mfi);
        const auto& cornerGradArr_y = cornerGradients[1].array(mfi);
        const auto& viscousTermArr = viscousTerms.array(mfi);


        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
          amrex::Real dudx = 0.5*(cornerGradArr_x(i,j,k,0) - cornerGradArr_x(i-1,j,k,0));
          amrex::Real dvdx = 0.5*(cornerGradArr_x(i,j,k,1) - cornerGradArr_x(i-1,j,k,1));

          amrex::Real dudy = 0.5*(cornerGradArr_y(i,j,k,0) - cornerGradArr_y(i,j-1,k,0));
          amrex::Real dvdy = 0.5*(cornerGradArr_y(i,j,k,1) - cornerGradArr_y(i,j-1,k,1));

          amrex::Real tau_xx = 2.0/3.0*mu*(2.0*dudx - dvdy);
          amrex::Real tau_yy = 2.0/3.0*mu*(2.0*dvdy - dudx);
          amrex::Real tau_xy = mu*(dudy + dvdx);
          amrex::Real tau_yx = tau_xy;

          amrex::Real Phi_x = consArr(i,j,k,1)/consArr(i,j,k,0)*tau_xx + consArr(i,j,k,2)/consArr(i,j,k,0)*tau_yx;
          amrex::Real Phi_y = consArr(i,j,k,1)/consArr(i,j,k,0)*tau_xy + consArr(i,j,k,2)/consArr(i,j,k,0)*tau_yy;

          viscousTermArr(i,j,k,0) = tau_xx; 
          viscousTermArr(i,j,k,1) = tau_xy;
          viscousTermArr(i,j,k,2) = tau_yy;
          viscousTermArr(i,j,k,3) = Phi_x;
          viscousTermArr(i,j,k,4) = Phi_y;

        });
      }
}
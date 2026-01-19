import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import gc
import os
from netCDF4 import Dataset
import netCDF4
import cartopy.crs as ccrs
import cartopy.feature as cfeature
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['figure.dpi'] = 100
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

def create_output_directories(base_path):
    """Create structured output directories for figures and results."""
    output_base = os.path.join(base_path, 'outputs')
    directories = [
        os.path.join(output_base, 'figures', 'seasonality'),
        os.path.join(output_base, 'figures', 'correlations'),
        os.path.join(output_base, 'figures', 'climatology'),
        os.path.join(output_base, 'data')
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created/verified directory: {directory}")
    
    return output_base

def load_reanalysis_data(base_path):
    """Load reanalysis data from netCDF files using netCDF4 for direct memory access."""
    print("Loading reanalysis data...")
    
    air_file = f"{base_path}/20th_Cent_Rean_v3/air.2m.mon.mean_v3.nc"
    precip_file = f"{base_path}/20th_Cent_Rean_v3/apcp.mon.mean_v3.nc"
    pres_file = f"{base_path}/20th_Cent_Rean_v3/pres.sfc.mon.mean_v3.nc"
    
    # Open datasets with netCDF4
    air_ds = Dataset(air_file)
    precip_ds = Dataset(precip_file)
    pres_ds = Dataset(pres_file)
    
    # Extract data arrays directly
    air_data = air_ds['air'][:]
    precip_data = precip_ds['apcp'][:]
    pres_data = pres_ds['pres'][:]
    
    # Extract coordinate variables
    time_air = netCDF4.num2date(air_ds['time'][:], air_ds['time'].units)
    lats = air_ds['lat'][:]
    lons = air_ds['lon'][:]
    
    print(f"\nReanalysis Data Format Information:")
    print(f"  Air temperature data:")
    print(f"    Shape: {air_data.shape} (time, lat, lon)")
    print(f"    Data type: {air_data.dtype}")
    print(f"    Min value: {np.nanmin(air_data):.2f} K")
    print(f"    Max value: {np.nanmax(air_data):.2f} K")
    print(f"  Precipitation data:")
    print(f"    Shape: {precip_data.shape} (time, lat, lon)")
    print(f"    Data type: {precip_data.dtype}")
    print(f"    Min value: {np.nanmin(precip_data):.4f} mm/day")
    print(f"    Max value: {np.nanmax(precip_data):.4f} mm/day")
    print(f"  Pressure data:")
    print(f"    Shape: {pres_data.shape} (time, lat, lon)")
    print(f"    Data type: {pres_data.dtype}")
    print(f"  Latitude range: {lats.min():.2f}° to {lats.max():.2f}° ({len(lats)} points)")
    print(f"  Longitude range: {lons.min():.2f}° to {lons.max():.2f}° ({len(lons)} points)")
    print(f"  Time range: {time_air[0]} to {time_air[-1]}")
    print(f"  Total time steps: {len(time_air)}")
    print(f"  Temporal resolution: Monthly")
    
    # Close datasets
    air_ds.close()
    precip_ds.close()
    pres_ds.close()
    
    return {
        'air': air_data,
        'precip': precip_data,
        'pres': pres_data,
        'time': time_air,
        'lats': lats,
        'lons': lons
    }

def load_tree_ring_data(base_path):
    """Load tree ring data from CSV files."""
    print("\nLoading tree ring data...")
    
    tree_data = {}
    
    try:
        # Read N-TREND2015_EUR from CSV
        file1 = f"{base_path}/Tree_ring_data/N-TREND2015_EUR.csv"
        df = pd.read_csv(file1, sep=',')
        tree_data['N-TREND2015_Sheet1'] = df
        print(f"\nN-TREND2015_EUR (CSV): shape {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
    except Exception as e:
        print(f"Error loading N-TREND2015 CSV: {e}")
    
    try:
        # Read sup1_recon_wang2022
        file2 = f"{base_path}/Tree_ring_data/sup1_recon_wang2022.csv"
        df = pd.read_csv(file2)
        tree_data['wang2022_Chronologies'] = df
        print(f"\nsup1_recon_wang2022 (CSV): shape {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
    except Exception as e:
        print(f"Error loading wang2022 CSV: {e}")
    
    return tree_data

def plot_data_timeline(tree_ring_data, output_path):
    """Create a timeline plot showing data availability for all sites."""
    print("\n" + "="*60)
    print("PLOTTING DATA TIMELINE")
    print("="*60)
    
    try:
        # Define sites to analyze
        target_sites = {
            'N-TREND': ['SFIN', 'JAEM', 'FORF', 'TAT', 'TYR', 'SCOT', 'TAA'],
            'wang2022': ['L105_MXD_RSFi_ratio', 'L20_MXD_RSFi_ratio', 'L135_MXD_RSFi_ratio', 'Quex_MXD_RSFi_ratio']
        }
        
        # Get site locations for display names
        site_locations = get_site_locations()
        
        # Collect timeline information for all sites
        timeline_data = []
        
        # Process N-TREND2015 data
        if 'N-TREND2015_Sheet1' in tree_ring_data:
            df = tree_ring_data['N-TREND2015_Sheet1']
            year_col = df.columns[0]
            available_sites = [col for col in target_sites['N-TREND'] if col in df.columns]
            
            for site in available_sites:
                data = df[site].values
                years = df[year_col].values
                valid = ~np.isnan(data)
                if valid.sum() > 0:
                    year_start = years[valid][0]
                    year_end = years[valid][-1]
                    location_name = site_locations.get(site, (0, 0, site))[2]
                    timeline_data.append({
                        'site': site,
                        'location': location_name,
                        'start': int(year_start),
                        'end': int(year_end),
                        'dataset': 'N-TREND',
                        'n_years': valid.sum()
                    })
        
        # Process wang2022 Chronologies data
        if 'wang2022_Chronologies' in tree_ring_data:
            df = tree_ring_data['wang2022_Chronologies']
            year_col = None
            for col in df.columns:
                if 'year' in str(col).lower():
                    year_col = col
                    break
            if year_col is None:
                year_col = df.columns[0]
            
            available_sites = [col for col in target_sites['wang2022'] if col in df.columns]
            
            for site in available_sites:
                data = df[site].values
                years = df[year_col].values
                valid = ~np.isnan(data)
                if valid.sum() > 0:
                    year_start = years[valid][0]
                    year_end = years[valid][-1]
                    location_name = site_locations.get(site, (0, 0, site))[2]
                    display_name = location_name.replace('Canada_QC_', '').replace('_', ' ')
                    timeline_data.append({
                        'site': site,
                        'location': display_name,
                        'start': int(year_start),
                        'end': int(year_end),
                        'dataset': 'Wang2022',
                        'n_years': valid.sum()
                    })
        
        if len(timeline_data) == 0:
            print("No timeline data to plot")
            return
        
        # Sort by start year
        timeline_data = sorted(timeline_data, key=lambda x: x['start'])
        
        # Create the timeline plot
        fig, ax = plt.subplots(figsize=(16, 10))
        
        colors = {'N-TREND': 'blue', 'Wang2022': 'red'}
        
        for i, site_info in enumerate(timeline_data):
            start = site_info['start']
            end = site_info['end']
            location = site_info['location']
            site_code = site_info['site']
            dataset = site_info['dataset']
            n_years = site_info['n_years']
            
            # Draw horizontal bar
            ax.barh(i, end - start, left=start, height=0.7, 
                   color=colors[dataset], alpha=0.6, edgecolor='black', linewidth=2)
            
            # Add text label with location on the left
            ax.text(start - 80, i, f"{location}", 
                   ha='right', va='center', fontsize=11, fontweight='bold')
            
            # Add site code in the middle of the bar
            mid_point = (start + end) / 2
            ax.text(mid_point, i, site_code, 
                   ha='center', va='center', fontsize=10, fontweight='bold',
                   color='black', bbox=dict(boxstyle='round,pad=0.4', 
                   facecolor='white', alpha=0.9, edgecolor='black', linewidth=1.5))
            
            # Add start year on the bar (left side)
            ax.text(start + 5, i, f"{start}", 
                   ha='left', va='center', fontsize=9, fontweight='bold', 
                   color='black', bbox=dict(boxstyle='round,pad=0.3', 
                   facecolor='white', alpha=0.9, edgecolor='black', linewidth=1))
            
            # Add end year on the bar (right side)
            ax.text(end - 5, i, f"{end}", 
                   ha='right', va='center', fontsize=9, fontweight='bold',
                   color='black', bbox=dict(boxstyle='round,pad=0.3', 
                   facecolor='white', alpha=0.9, edgecolor='black', linewidth=1))
            
            # Add duration to the right
            ax.text(end + 80, i, f"{n_years} years", 
                   ha='left', va='center', fontsize=10, fontweight='bold')
        
        # Set labels and title
        ax.set_xlabel('Year', fontsize=14, fontweight='bold')
        ax.set_ylabel('Site', fontsize=14, fontweight='bold')
        ax.set_title('Tree Ring Data Timeline - All Sites', fontsize=16, fontweight='bold', pad=20)
        
        # Configure y-axis
        ax.set_yticks(range(len(timeline_data)))
        ax.set_yticklabels([])  # Already labeled with text
        ax.set_ylim(-0.5, len(timeline_data) - 0.5)
        ax.invert_yaxis()  # Most recent on top
        
        # Configure x-axis with better visibility
        all_years = [s['start'] for s in timeline_data] + [s['end'] for s in timeline_data]
        x_min = min(all_years) - 100
        x_max = max(all_years) + 150
        ax.set_xlim(x_min, x_max)
        
        # Set major ticks every 50 years
        import matplotlib.ticker as ticker
        ax.xaxis.set_major_locator(ticker.MultipleLocator(50))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(10))
        ax.tick_params(axis='x', which='major', labelsize=11, length=8, width=2)
        ax.tick_params(axis='x', which='minor', length=4, width=1)
        
        # Add grid
        ax.grid(True, axis='x', which='major', alpha=0.5, linestyle='-', linewidth=1.5)
        ax.grid(True, axis='x', which='minor', alpha=0.2, linestyle='--', linewidth=0.5)
        ax.set_axisbelow(True)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='blue', alpha=0.6, edgecolor='black', linewidth=2, label='N-TREND European Sites'),
            Patch(facecolor='red', alpha=0.6, edgecolor='black', linewidth=2, label='Wang et al. 2022 Canadian Sites')
        ]
        ax.legend(handles=legend_elements, loc='lower left', fontsize=12, framealpha=0.95, 
                 edgecolor='black', fancybox=True)
        
        plt.tight_layout()
        output_file = os.path.join(output_path, 'figures', 'seasonality', 'data_timeline.png')
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_file}")
        plt.close()
        gc.collect()
        
        # Print summary statistics
        print("\nData Timeline Summary:")
        print(f"  Total sites: {len(timeline_data)}")
        print(f"  Overall time range: {min(s['start'] for s in timeline_data)} - {max(s['end'] for s in timeline_data)}")
        print(f"  Average data length: {np.mean([s['n_years'] for s in timeline_data]):.1f} years")
        print(f"  Longest record: {max(s['n_years'] for s in timeline_data)} years")
        print(f"  Shortest record: {min(s['n_years'] for s in timeline_data)} years")
        
    except Exception as e:
        print(f"Error plotting data timeline: {e}")
        import traceback
        traceback.print_exc()

def analyze_reanalysis_seasonality(reanalysis_data, output_path):
    """Analyze seasonality in reanalysis data using optimized computations."""
    print("\n" + "="*60)
    print("SEASONALITY ANALYSIS OF REANALYSIS DATA")
    print("="*60)
    
    try:
        # Convert to xarray DataArrays for efficient processing
        air_data = reanalysis_data['air']
        precip_data = reanalysis_data['precip']
        time_data = reanalysis_data['time']
        lats = reanalysis_data['lats']
        lons = reanalysis_data['lons']
        
        # Create xarray DataArrays
        air_da = xr.DataArray(air_data, 
                             coords={'time': time_data, 'lat': lats, 'lon': lons},
                             dims=['time', 'lat', 'lon'])
        precip_da = xr.DataArray(precip_data,
                                coords={'time': time_data, 'lat': lats, 'lon': lons},
                                dims=['time', 'lat', 'lon'])
        
        print(f"Air data shape: {air_da.shape}")
        print(f"Precip data shape: {precip_da.shape}")

        # Use groupby for efficient monthly climatology
        print("Computing monthly climatology...")
        air_clim = air_da.groupby('time.month').mean('time')
        precip_clim = precip_da.groupby('time.month').mean('time')
        
        print(f"Air temperature climatological mean shape: {air_clim.shape}")
        print(f"Precipitation climatological mean shape: {precip_clim.shape}")
        
        # Calculate spatial mean seasonality
        print("Computing spatial means...")
        air_clim_spatial = air_clim.mean(dim=['lat', 'lon'])
        precip_clim_spatial = precip_clim.mean(dim=['lat', 'lon'])
        
        # Create seasonality plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Global mean air temperature seasonality
        axes[0, 0].plot(air_clim_spatial.month, air_clim_spatial.values, 'o-', linewidth=2, markersize=8, color='red')
        axes[0, 0].set_xlabel('Month')
        axes[0, 0].set_ylabel('Temperature (K)')
        axes[0, 0].set_title('Global Mean Air Temperature Seasonality')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_xticks(range(1, 13))
        
        # Plot 2: Global mean precipitation seasonality
        axes[0, 1].plot(precip_clim_spatial.month, precip_clim_spatial.values, 'o-', color='blue', linewidth=2, markersize=8)
        axes[0, 1].set_xlabel('Month')
        axes[0, 1].set_ylabel('Precipitation (mm/day)')
        axes[0, 1].set_title('Global Mean Precipitation Seasonality')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_xticks(range(1, 13))
        
        # Plot 3: Air temperature amplitude map (max - min)
        print("Computing temperature amplitude...")
        air_amp = air_clim.max('month') - air_clim.min('month')
        im1 = axes[1, 0].contourf(air_amp['lon'], air_amp['lat'], air_amp.values, levels=20, cmap='RdYlBu_r')
        axes[1, 0].set_title('Temperature Seasonality Amplitude (max-min)')
        axes[1, 0].set_xlabel('Longitude')
        axes[1, 0].set_ylabel('Latitude')
        plt.colorbar(im1, ax=axes[1, 0], label='K')
        
        # Plot 4: Precipitation amplitude map
        print("Computing precipitation amplitude...")
        precip_amp = precip_clim.max('month') - precip_clim.min('month')
        im2 = axes[1, 1].contourf(precip_amp['lon'], precip_amp['lat'], precip_amp.values, levels=20, cmap='Blues')
        axes[1, 1].set_title('Precipitation Seasonality Amplitude (max-min)')
        axes[1, 1].set_xlabel('Longitude')
        axes[1, 1].set_ylabel('Latitude')
        plt.colorbar(im2, ax=axes[1, 1], label='mm/day')
        
        plt.tight_layout()
        output_file = os.path.join(output_path, 'figures', 'seasonality', 'reanalysis_seasonality.png')
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_file}")
        plt.close()
        gc.collect()
        
        return air_clim, precip_clim
        
    except Exception as e:
        print(f"Error in seasonality analysis: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def create_monthly_maps(reanalysis_data, output_path):
    """Create maps for each month to show seasonality."""
    print("\nCreating monthly climatology maps...")
    
    try:
        air_data = reanalysis_data['air']
        time_data = reanalysis_data['time']
        lats = reanalysis_data['lats']
        lons = reanalysis_data['lons']
        
        # Create xarray DataArray
        air_da = xr.DataArray(air_data, 
                             coords={'time': time_data, 'lat': lats, 'lon': lons},
                             dims=['time', 'lat', 'lon'])
        
        # Use groupby for efficiency
        air_clim = air_da.groupby('time.month').mean('time')
        
        fig, axes = plt.subplots(3, 4, figsize=(18, 12))
        axes = axes.flatten()
        
        for month in range(1, 13):
            print(f"  Processing month {month}...", end=' ')
            ax = axes[month - 1]
            data = air_clim.sel(month=month)
            im = ax.contourf(lons, lats, data.values, levels=15, cmap='RdYlBu_r')
            ax.set_title(f'Month {month}')
            ax.set_xlabel('Longitude')
            ax.set_ylabel('Latitude')
            plt.colorbar(im, ax=ax, label='K')
            print("done")
        
        plt.suptitle('Monthly Mean Air Temperature Climatology', fontsize=16, y=0.995)
        plt.tight_layout()
        output_file = os.path.join(output_path, 'figures', 'climatology', 'monthly_air_temp_maps.png')
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_file}")
        plt.close()
        gc.collect()
        
    except Exception as e:
        print(f"Error creating monthly maps: {e}")
        import traceback
        traceback.print_exc()

def get_site_locations():
    """Return coordinates for tree ring sites based on N-TREND and other sources.
    
    Returns dict with site names as keys and (lat, lon, location_name) tuples as values.
    Coordinates from the literature sources.
    """
    locations = {
        # N-TREND sites (European locations)
        'SFIN': (62.19, 28.19, 'South Finland'),  # 62.19.30, 28.19.30
        'JAEM': (63.30, 13.25, 'Jaemtland'),
        'FORF': (68.47, 15.43, 'Forfjorddalen'),
        'TAT': (48.5, 19.5, 'Tatra'),  # 48-49, 19-20
        'TYR': (47.30, 12.30, 'E Alps - Tyrol'),
        'SCOT': (57.08, -3.44, 'Scotland'),
        'TAA': (65.98, 17.09, 'Tjeggelvas-Arjeplog-Ammarnäs'),  # 65.54-66.36, 16.06-18.12 midpoint

        # Wang et al. 2022 / Northern Québec Transect
        # Genus: Picea, Species: mariana (Black Spruce)
        # QUEx corresponds to Quebec MXD site at 57.30, -76.00
        'L105_MXD_RSFi_ratio': (50.8, -68.8, 'Canada_QC_Manicouagan'),
        'L20_MXD_RSFi_ratio':  (54.6, -71.2, 'Canada_QC_Caniapiscau'),
        'L135_MXD_RSFi_ratio': (56.7, -74.0, 'Canada_QC_Kuujjuarapik_Inland'),
        'Quex_MXD_RSFi_ratio': (57.30, -76.00, 'Quebec')  # QUEx from the site data
    }
    return locations

def get_site_proxy_types():
    """Return proxy types (MXD, RW, etc.) for each site.
    
    Returns dict with site names as keys and proxy type as values.
    Based on the literature sources from N-TREND and Wang et al.
    """
    proxy_types = {
        # N-TREND sites
        'SFIN': 'MXD',      # South Finland - Maximum Density
        'JAEM': 'MXD',      # Jaemtland - Maximum Density
        'FORF': 'MXD',      # Forfjorddalen - Maximum Density
        'TAT': 'RW',        # Tatra - Ring Width
        'TYR': 'MXD',       # E Alps Tyrol - Maximum Density
        'SCOT': 'RW/BI',    # Scotland - Ring Width / Blue Intensity
        'TAA': 'MXD',       # Tjeggelvas-Arjeplog-Ammarnäs - Maximum Density
        
        # Wang et al. 2022 sites (all MXD)
        'L105_MXD_RSFi_ratio': 'MXD',
        'L20_MXD_RSFi_ratio': 'MXD',
        'L135_MXD_RSFi_ratio': 'MXD',
        'Quex_MXD_RSFi_ratio': 'MXD'  # Quebec MXD
    }
    return proxy_types

def display_site_information():
    """Display formatted information about all tree ring sites."""
    print("\n" + "="*80)
    print("TREE RING SITE INFORMATION")
    print("="*80)
    
    locations = get_site_locations()
    proxy_types = get_site_proxy_types()
    
    # Separate European and Canadian sites
    european_sites = {k: v for k, v in locations.items() if not k.endswith('_ratio')}
    canadian_sites = {k: v for k, v in locations.items() if k.endswith('_ratio')}
    
    # Display European sites
    print("\nEUROPEAN SITES (N-TREND):")
    print("-" * 80)
    print(f"{'Site Code':<10} {'Location':<35} {'Latitude':<12} {'Longitude':<12} {'Proxy'}")
    print("-" * 80)
    
    for site_code in sorted(european_sites.keys()):
        lat, lon, location = locations[site_code]
        proxy = proxy_types.get(site_code, 'N/A')
        lat_str = f"{lat:.2f}°N" if lat >= 0 else f"{abs(lat):.2f}°S"
        lon_str = f"{lon:.2f}°E" if lon >= 0 else f"{abs(lon):.2f}°W"
        print(f"{site_code:<10} {location:<35} {lat_str:<12} {lon_str:<12} {proxy}")
    
    # Display Canadian sites
    print("\nCANADIAN SITES (Wang et al. 2022 - Northern Québec Transect):")
    print("-" * 80)
    print(f"{'Site Code':<25} {'Location':<35} {'Latitude':<12} {'Longitude':<12} {'Proxy'}")
    print("-" * 80)
    
    for site_code in sorted(canadian_sites.keys()):
        lat, lon, location = locations[site_code]
        proxy = proxy_types.get(site_code, 'N/A')
        lat_str = f"{lat:.2f}°N" if lat >= 0 else f"{abs(lat):.2f}°S"
        lon_str = f"{lon:.2f}°E" if lon >= 0 else f"{abs(lon):.2f}°W"
        display_code = site_code.split('_')[0]  # Simplify display name
        print(f"{display_code:<25} {location:<35} {lat_str:<12} {lon_str:<12} {proxy}")
    
    print("\nPROXY TYPE LEGEND:")
    print("  MXD   = Maximum Latewood Density")
    print("  RW    = Ring Width")
    print("  BI    = Blue Intensity")
    print("  RW/BI = Combined Ring Width and Blue Intensity")
    print("\nTotal sites: {} (European: {}, Canadian: {})".format(
        len(locations), len(european_sites), len(canadian_sites)))
    print("="*80 + "\n")

def plot_site_locations(output_path):
    """Create a map showing all tree ring site locations."""
    print("\n" + "="*60)
    print("PLOTTING SITE LOCATIONS")
    print("="*60)
    
    try:
        # Get site locations
        site_locations = get_site_locations()
        
        # Create figure with cartopy projection (Orthographic for a nice globe view)
        fig = plt.figure(figsize=(16, 10))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Orthographic(
            central_longitude=-25, central_latitude=56))
        
        # Set extent to zoom in on the study region
        ax.set_extent([-85, 35, 38, 74], crs=ccrs.PlateCarree())
        
        # Add map features
        ax.coastlines(linewidth=0.8, zorder=2)
        ax.add_feature(cfeature.BORDERS, linewidth=0.6, alpha=0.6, zorder=2)
        ax.add_feature(cfeature.LAND, facecolor='#F5F5DC', alpha=0.8, zorder=1)
        ax.add_feature(cfeature.OCEAN, facecolor='#E3F2FD', alpha=0.8, zorder=0)
        ax.gridlines(linewidth=0.5, alpha=0.5, linestyle='--', color='gray')
        
        # Plot sites with different colors for different datasets
        european_sites = []
        canadian_sites = []
        
        for site_key, (lat, lon, location_name) in site_locations.items():
            if 'MXD' in site_key:
                # Canadian sites
                ax.plot(lon, lat, marker='o', color='red', markersize=12, 
                       transform=ccrs.PlateCarree(), zorder=10, markeredgecolor='darkred', markeredgewidth=2)
                canadian_sites.append(site_key)
                # Add label
                ax.text(lon, lat + 1.5, site_key.split('_')[0], 
                       transform=ccrs.PlateCarree(), fontsize=9, fontweight='bold',
                       ha='center', va='bottom', color='darkred',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='darkred'))
            else:
                # European sites
                ax.plot(lon, lat, marker='s', color='blue', markersize=12,
                       transform=ccrs.PlateCarree(), zorder=10, markeredgecolor='darkblue', markeredgewidth=2)
                european_sites.append(site_key)
                # Add label
                ax.text(lon, lat + 1.5, site_key,
                       transform=ccrs.PlateCarree(), fontsize=9, fontweight='bold',
                       ha='center', va='bottom', color='darkblue',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='darkblue'))
        
        # Add legend
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='s', color='w', markerfacecolor='blue', 
                   markersize=10, markeredgecolor='darkblue', markeredgewidth=2,
                   label=f'N-TREND Sites (n={len(european_sites)})'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
                   markersize=10, markeredgecolor='darkred', markeredgewidth=2,
                   label=f'Wang et al. 2022 Sites (n={len(canadian_sites)})')
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=11, framealpha=0.9)
        
        ax.set_title('Tree Ring Site Locations', fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        output_file = os.path.join(output_path, 'figures', 'seasonality', 'site_locations_map.png')
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_file}")
        plt.close()
        gc.collect()
        
        # Print site summary
        print("\nSite Summary:")
        print(f"  N-TREND European sites: {len(european_sites)}")
        for site in european_sites:
            lat, lon, location = site_locations[site]
            print(f"    {site}: {location} ({lat:.1f}°N, {lon:.1f}°E)")
        print(f"  Wang et al. 2022 Canadian sites: {len(canadian_sites)}")
        for site in canadian_sites:
            lat, lon, location = site_locations[site]
            print(f"    {site}: {location} ({lat:.1f}°N, {lon:.1f}°W)")
        
    except Exception as e:
        print(f"Error plotting site locations: {e}")
        import traceback
        traceback.print_exc()


def analyze_tree_ring_seasonality(reanalysis_data, tree_ring_data, output_path):
    """Analyze seasonality of tree-ring correlations with climate variables.
    
    Computes monthly correlations between tree-ring data and climate variables
    to identify which months are most important for tree growth.
    """
    print("\n" + "="*60)
    print("SEASONALITY ANALYSIS: TREE RING vs MONTHLY CLIMATE")
    print("="*60)
    
    # Define sites to analyze
    target_sites = {
        'N-TREND': ['SFIN', 'JAEM', 'FORF', 'TAT', 'TYR', 'SCOT', 'TAA'],
        'wang2022': ['L105_MXD_RSFi_ratio', 'L20_MXD_RSFi_ratio', 'L135_MXD_RSFi_ratio', 'Quex_MXD_RSFi_ratio']
    }
    
    # Get site locations
    site_locations = get_site_locations()
    
    try:
        # Extract data from reanalysis
        air_data = reanalysis_data['air']
        precip_data = reanalysis_data['precip']
        pres_data = reanalysis_data['pres']
        time_data = reanalysis_data['time']
        lats = reanalysis_data['lats']
        lons = reanalysis_data['lons']
        
        # Convert time to years and months (vectorized)
        years_all = time_data.year.values if hasattr(time_data, 'year') else np.array([t.year for t in time_data])
        months_all = time_data.month.values if hasattr(time_data, 'month') else np.array([t.month for t in time_data])
        
        print(f"\nReanalysis time range: {years_all.min()} to {years_all.max()}")
        
        # Extract tree ring data for target sites
        tree_indices = []
        
        # Process N-TREND2015 data
        if 'N-TREND2015_Sheet1' in tree_ring_data:
            df = tree_ring_data['N-TREND2015_Sheet1']
            year_col = df.columns[0]
            available_sites = [col for col in target_sites['N-TREND'] if col in df.columns]
            
            for site in available_sites:
                tree_indices.append({
                    'name': f'N-TREND_{site}',
                    'year_col': year_col,
                    'data_col': site,
                    'df': df
                })
        
        # Process wang2022 Chronologies data
        if 'wang2022_Chronologies' in tree_ring_data:
            df = tree_ring_data['wang2022_Chronologies']
            year_col = None
            for col in df.columns:
                if 'year' in str(col).lower():
                    year_col = col
                    break
            if year_col is None:
                year_col = df.columns[0]
            
            available_sites = [col for col in target_sites['wang2022'] if col in df.columns]
            
            for site in available_sites:
                tree_indices.append({
                    'name': f'wang2022_{site}',
                    'year_col': year_col,
                    'data_col': site,
                    'df': df
                })
        
        # Analyze seasonality for each tree ring site
        for tree_info in tree_indices:
            name = tree_info['name']
            df = tree_info['df']
            year_col = tree_info['year_col']
            data_col = tree_info['data_col']
            site_key = data_col
            
            # Get site location
            site_lat, site_lon, location_name = None, None, None
            if site_key in site_locations:
                site_lat, site_lon, location_name = site_locations[site_key]
            
            # Get tree ring chronology for this site
            tree_chrono = df[data_col].values
            years_tree = df[year_col].values
            
            # Filter valid data
            valid_tree = ~np.isnan(tree_chrono)
            tree_chrono = tree_chrono[valid_tree]
            years_tree = years_tree[valid_tree]
            
            # Find overlapping years with reanalysis
            year_min = max(int(years_all.min()), int(years_tree.min()))
            year_max = min(int(years_all.max()), int(years_tree.max()))
            
            if year_max - year_min < 10:
                print(f"\nSkipping {name}: insufficient overlap ({year_max - year_min} years)")
                continue
            
            print(f"\n{name} ({location_name}):")
            print(f"  Overlapping years: {year_min} to {year_max} ({year_max - year_min + 1} years)")
            
            # Extract climate data at site location
            if site_lat is not None and site_lon is not None:
                # Find nearest grid point
                lat_idx = np.argmin(np.abs(lats - site_lat))
                lon_idx = np.argmin(np.abs(lons - site_lon))
                
                # Compute monthly correlations
                monthly_corr_temp = np.zeros(12)
                monthly_corr_precip = np.zeros(12)
                monthly_corr_pres = np.zeros(12)
                monthly_pval_temp = np.zeros(12)
                monthly_pval_precip = np.zeros(12)
                monthly_pval_pres = np.zeros(12)
                
            # Vectorized alignment: create lookup dictionary for tree data
            tree_year_dict = {int(y): tree_chrono[i] for i, y in enumerate(years_tree)}
            
            for month in range(1, 13):
                # Get all data for this month in the overlapping period
                month_mask = (months_all == month) & (years_all >= year_min) & (years_all <= year_max)
                years_month = years_all[month_mask]
                air_month = air_data[month_mask, lat_idx, lon_idx]
                precip_month = precip_data[month_mask, lat_idx, lon_idx]
                pres_month = pres_data[month_mask, lat_idx, lon_idx]
                
                # Vectorized alignment using dictionary lookup
                tree_aligned = np.array([tree_year_dict.get(int(y), np.nan) for y in years_month])
                
                if np.sum(~np.isnan(tree_aligned)) > 10:
                    # Remove NaN values for temperature
                    valid = ~(np.isnan(tree_aligned) | np.isnan(air_month))
                    if valid.sum() > 10:
                        r, p = stats.pearsonr(tree_aligned[valid], air_month[valid])
                        monthly_corr_temp[month-1] = r
                        monthly_pval_temp[month-1] = p
                    
                    # Remove NaN values for precipitation
                    valid = ~(np.isnan(tree_aligned) | np.isnan(precip_month))
                    if valid.sum() > 10:
                        r, p = stats.pearsonr(tree_aligned[valid], precip_month[valid])
                        monthly_corr_precip[month-1] = r
                        monthly_pval_precip[month-1] = p
                    
                    # Remove NaN values for pressure
                    valid = ~(np.isnan(tree_aligned) | np.isnan(pres_month))
                    if valid.sum() > 10:
                        r, p = stats.pearsonr(tree_aligned[valid], pres_month[valid])
                        monthly_corr_pres[month-1] = r
                        monthly_pval_pres[month-1] = p
            
            # Create seasonality plot
            fig, axes = plt.subplots(3, 1, figsize=(12, 12))
            
            months = np.arange(1, 13)
            month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            
            # Temperature seasonality
            ax1 = axes[0]
            bars1 = ax1.bar(months, monthly_corr_temp, color=['red' if p < 0.05 else 'lightcoral' 
                                                               for p in monthly_pval_temp], 
                           edgecolor='black', linewidth=1.5)
            ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax1.set_ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
            ax1.set_title(f'Temperature Seasonality - {location_name}', fontsize=14, fontweight='bold')
            ax1.set_xticks(months)
            ax1.set_xticklabels(month_names)
            ax1.set_ylim(-1, 1)
            ax1.grid(True, alpha=0.3, axis='y')
            
            # Add significance markers
            for i, (corr, pval) in enumerate(zip(monthly_corr_temp, monthly_pval_temp)):
                if pval < 0.05:
                    ax1.text(i+1, corr + 0.05 * np.sign(corr), '*', 
                            ha='center', va='bottom' if corr > 0 else 'top', 
                            fontsize=16, fontweight='bold')
            
            # Precipitation seasonality
            ax2 = axes[1]
            bars2 = ax2.bar(months, monthly_corr_precip, color=['blue' if p < 0.05 else 'lightblue' 
                                                                 for p in monthly_pval_precip],
                           edgecolor='black', linewidth=1.5)
            ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax2.set_xlabel('Month', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
            ax2.set_title(f'Precipitation Seasonality - {location_name}', fontsize=14, fontweight='bold')
            ax2.set_xticks(months)
            ax2.set_xticklabels(month_names)
            ax2.set_ylim(-1, 1)
            ax2.grid(True, alpha=0.3, axis='y')
            
            # Add significance markers
            for i, (corr, pval) in enumerate(zip(monthly_corr_precip, monthly_pval_precip)):
                if pval < 0.05:
                    ax2.text(i+1, corr + 0.05 * np.sign(corr), '*', 
                            ha='center', va='bottom' if corr > 0 else 'top', 
                            fontsize=16, fontweight='bold')
            
            # Pressure seasonality
            ax3 = axes[2]
            bars3 = ax3.bar(months, monthly_corr_pres, color=['green' if p < 0.05 else 'lightgreen' 
                                                               for p in monthly_pval_pres],
                           edgecolor='black', linewidth=1.5)
            ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax3.set_xlabel('Month', fontsize=12, fontweight='bold')
            ax3.set_ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
            ax3.set_title(f'Sea Level Pressure Seasonality - {location_name}', fontsize=14, fontweight='bold')
            ax3.set_xticks(months)
            ax3.set_xticklabels(month_names)
            ax3.set_ylim(-1, 1)
            ax3.grid(True, alpha=0.3, axis='y')
            
            # Add significance markers
            for i, (corr, pval) in enumerate(zip(monthly_corr_pres, monthly_pval_pres)):
                if pval < 0.05:
                    ax3.text(i+1, corr + 0.05 * np.sign(corr), '*', 
                            ha='center', va='bottom' if corr > 0 else 'top', 
                            fontsize=16, fontweight='bold')
            
            plt.suptitle(f'Monthly Climate Correlations: {name}', fontsize=16, fontweight='bold', y=0.995)
            plt.tight_layout()
            
            filename = f"seasonality_{name.replace('/', '_').replace(' ', '_')}.png"
            output_file = os.path.join(output_path, 'figures', 'seasonality', filename)
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"  Saved: {output_file}")
            plt.close()
            gc.collect()
            
            # Print summary
            print(f"  Temperature - Most correlated months:")
            top_temp_idx = np.argsort(np.abs(monthly_corr_temp))[-3:][::-1]
            for idx in top_temp_idx:
                if monthly_pval_temp[idx] < 0.05:
                    sig = " *"
                else:
                    sig = ""
                print(f"    {month_names[idx]}: r={monthly_corr_temp[idx]:.3f} (p={monthly_pval_temp[idx]:.3f}){sig}")
            
            print(f"  Precipitation - Most correlated months:")
            top_precip_idx = np.argsort(np.abs(monthly_corr_precip))[-3:][::-1]
            for idx in top_precip_idx:
                if monthly_pval_precip[idx] < 0.05:
                    sig = " *"
                else:
                    sig = ""
                print(f"    {month_names[idx]}: r={monthly_corr_precip[idx]:.3f} (p={monthly_pval_precip[idx]:.3f}){sig}")
            
            print(f"  Sea Level Pressure - Most correlated months:")
            top_pres_idx = np.argsort(np.abs(monthly_corr_pres))[-3:][::-1]
            for idx in top_pres_idx:
                if monthly_pval_pres[idx] < 0.05:
                    sig = " *"
                else:
                    sig = ""
                print(f"    {month_names[idx]}: r={monthly_corr_pres[idx]:.3f} (p={monthly_pval_pres[idx]:.3f}){sig}")
            
    except Exception as e:
        print(f"Error in seasonality analysis: {e}")
        import traceback
        traceback.print_exc()

def analyze_tree_ring_seasonality_lagged(reanalysis_data, tree_ring_data, output_path):
    """Analyze seasonality of tree-ring correlations with climate variables over 24 months (prior year + current year).
    
    This analyzes correlations with all 12 months of the previous year plus all 12 months of the current year
    to capture potential legacy effects and full annual cycle on tree growth.
    """
    print("\n" + "="*60)
    print("SEASONALITY ANALYSIS: TREE RING vs 24-MONTH CLIMATE (PRIOR YEAR + CURRENT YEAR)")
    print("="*60)
    
    # Define sites to analyze
    target_sites = {
        'N-TREND': ['SFIN', 'JAEM', 'FORF', 'TAT', 'TYR', 'SCOT', 'TAA'],
        'wang2022': ['L105_MXD_RSFi_ratio', 'L20_MXD_RSFi_ratio', 'L135_MXD_RSFi_ratio', 'Quex_MXD_RSFi_ratio']
    }
    
    # Get site locations
    site_locations = get_site_locations()
    
    try:
        # Extract data from reanalysis
        air_data = reanalysis_data['air']
        precip_data = reanalysis_data['precip']
        pres_data = reanalysis_data['pres']
        time_data = reanalysis_data['time']
        lats = reanalysis_data['lats']
        lons = reanalysis_data['lons']
        
        # Convert time to years and months (vectorized)
        years_all = time_data.year.values if hasattr(time_data, 'year') else np.array([t.year for t in time_data])
        months_all = time_data.month.values if hasattr(time_data, 'month') else np.array([t.month for t in time_data])
        
        print(f"\nReanalysis time range: {years_all.min()} to {years_all.max()}")
        
        # Extract tree ring data for target sites
        tree_indices = []
        
        # Process N-TREND2015 data
        if 'N-TREND2015_Sheet1' in tree_ring_data:
            df = tree_ring_data['N-TREND2015_Sheet1']
            year_col = df.columns[0]
            available_sites = [col for col in target_sites['N-TREND'] if col in df.columns]
            
            for site in available_sites:
                tree_indices.append({
                    'name': f'N-TREND_{site}',
                    'year_col': year_col,
                    'data_col': site,
                    'df': df
                })
        
        # Process wang2022 Chronologies data
        if 'wang2022_Chronologies' in tree_ring_data:
            df = tree_ring_data['wang2022_Chronologies']
            year_col = None
            for col in df.columns:
                if 'year' in str(col).lower():
                    year_col = col
                    break
            if year_col is None:
                year_col = df.columns[0]
            
            available_sites = [col for col in target_sites['wang2022'] if col in df.columns]
            
            for site in available_sites:
                tree_indices.append({
                    'name': f'wang2022_{site}',
                    'year_col': year_col,
                    'data_col': site,
                    'df': df
                })
        
        # Analyze seasonality for each tree ring site
        for tree_info in tree_indices:
            name = tree_info['name']
            df = tree_info['df']
            year_col = tree_info['year_col']
            data_col = tree_info['data_col']
            site_key = data_col
            
            # Get site location
            site_lat, site_lon, location_name = None, None, None
            if site_key in site_locations:
                site_lat, site_lon, location_name = site_locations[site_key]
            
            # Get tree ring chronology for this site
            tree_chrono = df[data_col].values
            years_tree = df[year_col].values
            
            # Filter valid data
            valid_tree = ~np.isnan(tree_chrono)
            tree_chrono = tree_chrono[valid_tree]
            years_tree = years_tree[valid_tree]
            
            # Find overlapping years with reanalysis
            year_min = max(int(years_all.min()), int(years_tree.min()))
            year_max = min(int(years_all.max()), int(years_tree.max()))
            
            if year_max - year_min < 10:
                print(f"\nSkipping {name}: insufficient overlap ({year_max - year_min} years)")
                continue
            
            print(f"\n{name} ({location_name}):")
            print(f"  Overlapping years: {year_min} to {year_max} ({year_max - year_min + 1} years)")
            print(f"  Analyzing 24 months: 12 months of prior year + 12 months of current year")
            
            # Extract climate data at site location
            if site_lat is not None and site_lon is not None:
                # Find nearest grid point
                lat_idx = np.argmin(np.abs(lats - site_lat))
                lon_idx = np.argmin(np.abs(lons - site_lon))
                
                # Define 24 months: 12 from prior year + 12 from current year
                # Prior year: Jan-1y to Dec-1y
                # Current year: Jan to Dec
                lagged_months = list(range(1, 13)) + list(range(1, 13))  # 1-12, 1-12
                lagged_year_offsets = [-1] * 12 + [0] * 12  # Prior year offsets then current year
                
                # Month labels with year indicators
                month_abbrev = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
                month_labels = [f"{m}-1y" for m in month_abbrev] + month_abbrev
                
                monthly_corr_temp = np.zeros(24)
                monthly_corr_precip = np.zeros(24)
                monthly_corr_pres = np.zeros(24)
                monthly_pval_temp = np.zeros(24)
                monthly_pval_precip = np.zeros(24)
                monthly_pval_pres = np.zeros(24)
                
            # Vectorized alignment: create lookup dictionary for tree data
            tree_year_dict = {int(y): tree_chrono[i] for i, y in enumerate(years_tree)}
            
            for lag_idx, (month, year_offset) in enumerate(zip(lagged_months, lagged_year_offsets)):
                # Get all data for this month in the overlapping period
                # For prior year months (year_offset=-1), we need years_all >= year_min+1 (since we're looking at year-1)
                if year_offset == -1:
                    month_mask = (months_all == month) & (years_all >= year_min + 1) & (years_all <= year_max)
                else:
                    month_mask = (months_all == month) & (years_all >= year_min) & (years_all <= year_max)
                
                years_month = years_all[month_mask]
                air_month = air_data[month_mask, lat_idx, lon_idx]
                precip_month = precip_data[month_mask, lat_idx, lon_idx]
                pres_month = pres_data[month_mask, lat_idx, lon_idx]
                
                # For lagged analysis: correlate with tree ring year = current year + year_offset
                # If year_offset = -1, we correlate Jan-1y to Dec-1y of year Y-1 with tree rings of year Y
                # So we need to shift: tree year = years_month - year_offset
                tree_aligned_years = years_month - year_offset
                tree_aligned = np.array([tree_year_dict.get(int(y), np.nan) for y in tree_aligned_years])
                
                if np.sum(~np.isnan(tree_aligned)) > 10:
                    # Remove NaN values for temperature
                    valid = ~(np.isnan(tree_aligned) | np.isnan(air_month))
                    if valid.sum() > 10:
                        r, p = stats.pearsonr(tree_aligned[valid], air_month[valid])
                        monthly_corr_temp[lag_idx] = r
                        monthly_pval_temp[lag_idx] = p
                    
                    # Remove NaN values for precipitation
                    valid = ~(np.isnan(tree_aligned) | np.isnan(precip_month))
                    if valid.sum() > 10:
                        r, p = stats.pearsonr(tree_aligned[valid], precip_month[valid])
                        monthly_corr_precip[lag_idx] = r
                        monthly_pval_precip[lag_idx] = p
                    
                    # Remove NaN values for pressure
                    valid = ~(np.isnan(tree_aligned) | np.isnan(pres_month))
                    if valid.sum() > 10:
                        r, p = stats.pearsonr(tree_aligned[valid], pres_month[valid])
                        monthly_corr_pres[lag_idx] = r
                        monthly_pval_pres[lag_idx] = p
            
            # Create seasonality plot for 24-month lagged data
            fig, axes = plt.subplots(3, 1, figsize=(16, 12))
            
            x_positions = np.arange(24)
            
            # Temperature seasonality
            ax1 = axes[0]
            bars1 = ax1.bar(x_positions, monthly_corr_temp, color=['red' if p < 0.05 else 'lightcoral' 
                                                               for p in monthly_pval_temp], 
                           edgecolor='black', linewidth=1.5)
            ax1.axvline(x=11.5, color='black', linestyle='--', linewidth=2, label='Year boundary')
            ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax1.set_ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
            ax1.set_title(f'Temperature Seasonality (24 months) - {location_name}', fontsize=14, fontweight='bold')
            ax1.set_xticks(x_positions)
            ax1.set_xticklabels(month_labels, rotation=45, ha='right', fontsize=9)
            ax1.set_ylim(-1, 1)
            ax1.grid(True, alpha=0.3, axis='y')
            ax1.legend(loc='upper right')
            
            # Add significance markers
            for i, (corr, pval) in enumerate(zip(monthly_corr_temp, monthly_pval_temp)):
                if pval < 0.05:
                    ax1.text(i, corr + 0.05 * np.sign(corr), '*', 
                            ha='center', va='bottom' if corr > 0 else 'top', 
                            fontsize=16, fontweight='bold')
            
            # Precipitation seasonality
            ax2 = axes[1]
            bars2 = ax2.bar(x_positions, monthly_corr_precip, color=['blue' if p < 0.05 else 'lightblue' 
                                                                 for p in monthly_pval_precip],
                           edgecolor='black', linewidth=1.5)
            ax2.axvline(x=11.5, color='black', linestyle='--', linewidth=2, label='Year boundary')
            ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax2.set_ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
            ax2.set_title(f'Precipitation Seasonality (24 months) - {location_name}', fontsize=14, fontweight='bold')
            ax2.set_xticks(x_positions)
            ax2.set_xticklabels(month_labels, rotation=45, ha='right', fontsize=9)
            ax2.set_ylim(-1, 1)
            ax2.grid(True, alpha=0.3, axis='y')
            ax2.legend(loc='upper right')
            
            # Add significance markers
            for i, (corr, pval) in enumerate(zip(monthly_corr_precip, monthly_pval_precip)):
                if pval < 0.05:
                    ax2.text(i, corr + 0.05 * np.sign(corr), '*', 
                            ha='center', va='bottom' if corr > 0 else 'top', 
                            fontsize=16, fontweight='bold')
            
            # Pressure seasonality
            ax3 = axes[2]
            bars3 = ax3.bar(x_positions, monthly_corr_pres, color=['green' if p < 0.05 else 'lightgreen' 
                                                               for p in monthly_pval_pres],
                           edgecolor='black', linewidth=1.5)
            ax3.axvline(x=11.5, color='black', linestyle='--', linewidth=2, label='Year boundary')
            ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax3.set_xlabel('Month', fontsize=12, fontweight='bold')
            ax3.set_ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
            ax3.set_title(f'Sea Level Pressure Seasonality (24 months) - {location_name}', fontsize=14, fontweight='bold')
            ax3.set_xticks(x_positions)
            ax3.set_xticklabels(month_labels, rotation=45, ha='right', fontsize=9)
            ax3.set_ylim(-1, 1)
            ax3.grid(True, alpha=0.3, axis='y')
            ax3.legend(loc='upper right')
            
            # Add significance markers
            for i, (corr, pval) in enumerate(zip(monthly_corr_pres, monthly_pval_pres)):
                if pval < 0.05:
                    ax3.text(i, corr + 0.05 * np.sign(corr), '*', 
                            ha='center', va='bottom' if corr > 0 else 'top', 
                            fontsize=16, fontweight='bold')
            
            plt.suptitle(f'24-Month Climate Correlations (Prior Year + Current Year): {name}', fontsize=16, fontweight='bold', y=0.995)
            plt.tight_layout()
            
            filename = f"seasonality_lagged_{name.replace('/', '_').replace(' ', '_')}.png"
            output_file = os.path.join(output_path, 'figures', 'seasonality', filename)
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"  Saved: {output_file}")
            plt.close()
            gc.collect()
            
            # Print summary for prior year and current year
            print(f"\n  Prior Year (Year-1):")
            print(f"    Temperature - Most correlated months:")
            top_temp_idx_prior = np.argsort(np.abs(monthly_corr_temp[:12]))[-3:][::-1]
            for idx in top_temp_idx_prior:
                if monthly_pval_temp[idx] < 0.05:
                    sig = " *"
                else:
                    sig = ""
                print(f"      {month_labels[idx]}: r={monthly_corr_temp[idx]:.3f} (p={monthly_pval_temp[idx]:.3f}){sig}")
            
            print(f"    Precipitation - Most correlated months:")
            top_precip_idx_prior = np.argsort(np.abs(monthly_corr_precip[:12]))[-3:][::-1]
            for idx in top_precip_idx_prior:
                if monthly_pval_precip[idx] < 0.05:
                    sig = " *"
                else:
                    sig = ""
                print(f"      {month_labels[idx]}: r={monthly_corr_precip[idx]:.3f} (p={monthly_pval_precip[idx]:.3f}){sig}")
            
            print(f"    Sea Level Pressure - Most correlated months:")
            top_pres_idx_prior = np.argsort(np.abs(monthly_corr_pres[:12]))[-3:][::-1]
            for idx in top_pres_idx_prior:
                if monthly_pval_pres[idx] < 0.05:
                    sig = " *"
                else:
                    sig = ""
                print(f"      {month_labels[idx]}: r={monthly_corr_pres[idx]:.3f} (p={monthly_pval_pres[idx]:.3f}){sig}")
            
            print(f"\n  Current Year (Year 0):")
            print(f"    Temperature - Most correlated months:")
            top_temp_idx_curr = np.argsort(np.abs(monthly_corr_temp[12:]))[-3:][::-1] + 12
            for idx in top_temp_idx_curr:
                if monthly_pval_temp[idx] < 0.05:
                    sig = " *"
                else:
                    sig = ""
                print(f"      {month_labels[idx]}: r={monthly_corr_temp[idx]:.3f} (p={monthly_pval_temp[idx]:.3f}){sig}")
            
            print(f"    Precipitation - Most correlated months:")
            top_precip_idx_curr = np.argsort(np.abs(monthly_corr_precip[12:]))[-3:][::-1] + 12
            for idx in top_precip_idx_curr:
                if monthly_pval_precip[idx] < 0.05:
                    sig = " *"
                else:
                    sig = ""
                print(f"      {month_labels[idx]}: r={monthly_corr_precip[idx]:.3f} (p={monthly_pval_precip[idx]:.3f}){sig}")
            
            print(f"    Sea Level Pressure - Most correlated months:")
            top_pres_idx_curr = np.argsort(np.abs(monthly_corr_pres[12:]))[-3:][::-1] + 12
            for idx in top_pres_idx_curr:
                if monthly_pval_pres[idx] < 0.05:
                    sig = " *"
                else:
                    sig = ""
                print(f"      {month_labels[idx]}: r={monthly_corr_pres[idx]:.3f} (p={monthly_pval_pres[idx]:.3f}){sig}")
            
    except Exception as e:
        print(f"Error in lagged seasonality analysis: {e}")
        import traceback
        traceback.print_exc()


def create_overall_seasonality_plot(reanalysis_data, tree_ring_data, output_path):
    """Create an overall seasonality plot combining all tree-ring sites."""
    print("\n" + "="*60)
    print("CREATING OVERALL SEASONALITY PLOT")
    print("="*60)
    
    # Define sites to analyze
    target_sites = {
        'N-TREND': ['SFIN', 'JAEM', 'FORF', 'TAT', 'TYR', 'SCOT', 'TAA'],
        'wang2022': ['L105_MXD_RSFi_ratio', 'L20_MXD_RSFi_ratio', 'L135_MXD_RSFi_ratio', 'Quex_MXD_RSFi_ratio']
    }
    
    # Get site locations
    site_locations = get_site_locations()
    
    try:
        # Extract data from reanalysis
        air_data = reanalysis_data['air']
        precip_data = reanalysis_data['precip']
        pres_data = reanalysis_data['pres']
        time_data = reanalysis_data['time']
        lats = reanalysis_data['lats']
        lons = reanalysis_data['lons']
        
        # Convert time to years and months
        years_all = np.array([t.year for t in time_data])
        months_all = np.array([t.month for t in time_data])
        
        # Extract tree ring data for target sites
        tree_indices = []
        
        # Process N-TREND2015 data
        if 'N-TREND2015_Sheet1' in tree_ring_data:
            df = tree_ring_data['N-TREND2015_Sheet1']
            year_col = df.columns[0]
            available_sites = [col for col in target_sites['N-TREND'] if col in df.columns]
            
            for site in available_sites:
                tree_indices.append({
                    'name': site,
                    'display_name': site,
                    'year_col': year_col,
                    'data_col': site,
                    'df': df
                })
        
        # Process wang2022 Chronologies data
        if 'wang2022_Chronologies' in tree_ring_data:
            df = tree_ring_data['wang2022_Chronologies']
            year_col = None
            for col in df.columns:
                if 'year' in str(col).lower():
                    year_col = col
                    break
            if year_col is None:
                year_col = df.columns[0]
            
            available_sites = [col for col in target_sites['wang2022'] if col in df.columns]
            
            for site in available_sites:
                site_name = site.split('_')[0]  # Extract L105, L20, etc.
                tree_indices.append({
                    'name': site,
                    'display_name': site_name,
                    'year_col': year_col,
                    'data_col': site,
                    'df': df
                })
        
        # Store correlations for all sites
        all_temp_corrs = []
        all_precip_corrs = []
        all_pres_corrs = []
        site_names = []
        
        # Analyze seasonality for each tree ring site
        for tree_info in tree_indices:
            name = tree_info['name']
            display_name = tree_info['display_name']
            df = tree_info['df']
            year_col = tree_info['year_col']
            data_col = tree_info['data_col']
            site_key = data_col
            
            # Get site location
            site_lat, site_lon, location_name = None, None, None
            if site_key in site_locations:
                site_lat, site_lon, location_name = site_locations[site_key]
            
            if site_lat is None or site_lon is None:
                continue
            
            # Get tree ring chronology for this site
            tree_chrono = df[data_col].values
            years_tree = df[year_col].values
            
            # Filter valid data
            valid_tree = ~np.isnan(tree_chrono)
            tree_chrono = tree_chrono[valid_tree]
            years_tree = years_tree[valid_tree]
            
            # Find overlapping years with reanalysis
            year_min = max(int(years_all.min()), int(years_tree.min()))
            year_max = min(int(years_all.max()), int(years_tree.max()))
            
            if year_max - year_min < 10:
                continue
            
            # Find nearest grid point
            lat_idx = np.argmin(np.abs(lats - site_lat))
            lon_idx = np.argmin(np.abs(lons - site_lon))
            
            # Compute monthly correlations
            monthly_corr_temp = np.zeros(12)
            monthly_corr_precip = np.zeros(12)
            monthly_corr_pres = np.zeros(12)
            
            # Vectorized alignment: create lookup dictionary for tree data
            tree_year_dict = {int(y): tree_chrono[i] for i, y in enumerate(years_tree)}
            
            for month in range(1, 13):
                # Get all data for this month in the overlapping period
                month_mask = (months_all == month) & (years_all >= year_min) & (years_all <= year_max)
                years_month = years_all[month_mask]
                air_month = air_data[month_mask, lat_idx, lon_idx]
                precip_month = precip_data[month_mask, lat_idx, lon_idx]
                pres_month = pres_data[month_mask, lat_idx, lon_idx]
                
                # Vectorized alignment using dictionary lookup
                tree_aligned = np.array([tree_year_dict.get(int(y), np.nan) for y in years_month])
                
                if np.sum(~np.isnan(tree_aligned)) > 10:
                    # Remove NaN values for temperature
                    valid = ~(np.isnan(tree_aligned) | np.isnan(air_month))
                    if valid.sum() > 10:
                        r, p = stats.pearsonr(tree_aligned[valid], air_month[valid])
                        monthly_corr_temp[month-1] = r
                    
                    # Remove NaN values for precipitation
                    valid = ~(np.isnan(tree_aligned) | np.isnan(precip_month))
                    if valid.sum() > 10:
                        r, p = stats.pearsonr(tree_aligned[valid], precip_month[valid])
                        monthly_corr_precip[month-1] = r
                    
                    # Remove NaN values for pressure
                    valid = ~(np.isnan(tree_aligned) | np.isnan(pres_month))
                    if valid.sum() > 10:
                        r, p = stats.pearsonr(tree_aligned[valid], pres_month[valid])
                        monthly_corr_pres[month-1] = r
            
            all_temp_corrs.append(monthly_corr_temp)
            all_precip_corrs.append(monthly_corr_precip)
            all_pres_corrs.append(monthly_corr_pres)
            site_names.append(f"{display_name}\n({location_name})")
        
        if len(all_temp_corrs) == 0:
            print("No valid sites for overall seasonality plot")
            return
        
        # Convert to arrays
        all_temp_corrs = np.array(all_temp_corrs)
        all_precip_corrs = np.array(all_precip_corrs)
        all_pres_corrs = np.array(all_pres_corrs)
        
        # Calculate average correlations across all sites
        avg_temp_corrs = np.nanmean(all_temp_corrs, axis=0)
        avg_precip_corrs = np.nanmean(all_precip_corrs, axis=0)
        avg_pres_corrs = np.nanmean(all_pres_corrs, axis=0)

        # Compute per-site statistics (mean across months, and std across months)
        site_mean_temp = np.nanmean(all_temp_corrs, axis=1)
        site_std_temp = np.nanstd(all_temp_corrs, axis=1)
        site_mean_precip = np.nanmean(all_precip_corrs, axis=1)
        site_std_precip = np.nanstd(all_precip_corrs, axis=1)
        site_mean_pres = np.nanmean(all_pres_corrs, axis=1)
        site_std_pres = np.nanstd(all_pres_corrs, axis=1)

        # Build a table (DataFrame) for easy export / copy into manuscript
        try:
            import pandas as _pd
            table_df = _pd.DataFrame({
                'site': site_names,
                'mean_temp_r': site_mean_temp,
                'std_temp_r': site_std_temp,
                'mean_precip_r': site_mean_precip,
                'std_precip_r': site_std_precip,
                'mean_pres_r': site_mean_pres,
                'std_pres_r': site_std_pres
            })
            # Print table to console
            print('\nPer-site mean correlations (averaged across months):')
            print(table_df.to_string(index=False, float_format='%.3f'))

            # Save CSV for inclusion in reports
            csv_out = os.path.join(output_path, 'data', 'overall_site_correlations.csv')
            table_df.to_csv(csv_out, index=False)
            print(f"Saved per-site correlation table: {csv_out}")
        except Exception as e:
            print(f"Could not build/save per-site table: {e}")
        
        # Define month names for output
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        # Print correlation statistics
        print("\nAverage Monthly Correlation Coefficients:")
        print("\nTemperature:")
        for i, month_name in enumerate(month_names):
            print(f"  {month_name}: r={avg_temp_corrs[i]:.3f}")
        print(f"  Overall Average: r={np.mean(avg_temp_corrs):.3f}")
        
        print("\nPrecipitation:")
        for i, month_name in enumerate(month_names):
            print(f"  {month_name}: r={avg_precip_corrs[i]:.3f}")
        print(f"  Overall Average: r={np.mean(avg_precip_corrs):.3f}")
        
        print("\nSea Level Pressure:")
        for i, month_name in enumerate(month_names):
            print(f"  {month_name}: r={avg_pres_corrs[i]:.3f}")
        print(f"  Overall Average: r={np.mean(avg_pres_corrs):.3f}")
        
        # Create overall seasonality plot with mean +/- std shading
        fig, axes = plt.subplots(3, 2, figsize=(16, 18))

        months = np.arange(1, 13)
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

        # Compute standard deviation across sites
        std_temp_corrs = np.std(all_temp_corrs, axis=0)
        std_precip_corrs = np.std(all_precip_corrs, axis=0)
        std_pres_corrs = np.std(all_pres_corrs, axis=0)

        # Plot 1: Temperature correlations - all sites as lines + mean +/- std
        ax1 = axes[0, 0]
        for i, site_name in enumerate(site_names):
            ax1.plot(months, all_temp_corrs[i], 'o-', linewidth=1.5, markersize=5, label=site_name, alpha=0.6)
        ax1.plot(months, avg_temp_corrs, 'o-', linewidth=3, markersize=7, color='black', label='Mean', zorder=10)
        ax1.fill_between(months, avg_temp_corrs - std_temp_corrs, avg_temp_corrs + std_temp_corrs, color='black', alpha=0.15,
                         label='Std dev')
        ax1.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
        ax1.set_ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
        ax1.set_title('Temperature Seasonality - All Sites (mean ± std)', fontsize=14, fontweight='bold')
        ax1.set_xticks(months)
        ax1.set_xticklabels(month_names)
        ax1.set_ylim(-1, 1)
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8, loc='best', ncol=2)

        # Plot 2: Precipitation correlations - all sites as lines + mean ± std
        ax2 = axes[0, 1]
        for i, site_name in enumerate(site_names):
            ax2.plot(months, all_precip_corrs[i], 'o-', linewidth=1.5, markersize=5, label=site_name, alpha=0.6)
        ax2.plot(months, avg_precip_corrs, 'o-', linewidth=3, markersize=7, color='black', label='Mean', zorder=10)
        ax2.fill_between(months, avg_precip_corrs - std_precip_corrs, avg_precip_corrs + std_precip_corrs, color='black', alpha=0.15)
        ax2.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
        ax2.set_ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
        ax2.set_title('Precipitation Seasonality - All Sites (mean ± std)', fontsize=14, fontweight='bold')
        ax2.set_xticks(months)
        ax2.set_xticklabels(month_names)
        ax2.set_ylim(-1, 1)
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=8, loc='best', ncol=2)

        # Plot 3: Pressure correlations - all sites as lines + mean ± std
        ax3 = axes[1, 0]
        for i, site_name in enumerate(site_names):
            ax3.plot(months, all_pres_corrs[i], 'o-', linewidth=1.5, markersize=5, label=site_name, alpha=0.6)
        ax3.plot(months, avg_pres_corrs, 'o-', linewidth=3, markersize=7, color='black', label='Mean', zorder=10)
        ax3.fill_between(months, avg_pres_corrs - std_pres_corrs, avg_pres_corrs + std_pres_corrs, color='black', alpha=0.15)
        ax3.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
        ax3.set_ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
        ax3.set_title('Sea Level Pressure Seasonality - All Sites (mean ± std)', fontsize=14, fontweight='bold')
        ax3.set_xticks(months)
        ax3.set_xticklabels(month_names)
        ax3.set_ylim(-1, 1)
        ax3.grid(True, alpha=0.3)
        ax3.legend(fontsize=8, loc='best', ncol=2)

        # Plot 4: Temperature correlations - heatmap
        ax4 = axes[1, 1]
        im1 = ax4.imshow(all_temp_corrs, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
        ax4.set_yticks(range(len(site_names)))
        ax4.set_yticklabels(site_names, fontsize=9)
        ax4.set_xticks(range(12))
        ax4.set_xticklabels(month_names)
        ax4.set_xlabel('Month', fontsize=12, fontweight='bold')
        ax4.set_title('Temperature Seasonality Heatmap', fontsize=14, fontweight='bold')
        cbar1 = plt.colorbar(im1, ax=ax4)
        cbar1.set_label('Correlation', fontsize=10)

        # Plot 5: Precipitation correlations - heatmap
        ax5 = axes[2, 0]
        im2 = ax5.imshow(all_precip_corrs, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
        ax5.set_yticks(range(len(site_names)))
        ax5.set_yticklabels(site_names, fontsize=9)
        ax5.set_xticks(range(12))
        ax5.set_xticklabels(month_names)
        ax5.set_xlabel('Month', fontsize=12, fontweight='bold')
        ax5.set_title('Precipitation Seasonality Heatmap', fontsize=14, fontweight='bold')
        cbar2 = plt.colorbar(im2, ax=ax5)
        cbar2.set_label('Correlation', fontsize=10)

        # Plot 6: Pressure correlations - heatmap
        ax6 = axes[2, 1]
        im3 = ax6.imshow(all_pres_corrs, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
        ax6.set_yticks(range(len(site_names)))
        ax6.set_yticklabels(site_names, fontsize=9)
        ax6.set_xticks(range(12))
        ax6.set_xticklabels(month_names)
        ax6.set_xlabel('Month', fontsize=12, fontweight='bold')
        ax6.set_title('Sea Level Pressure Seasonality Heatmap', fontsize=14, fontweight='bold')
        cbar3 = plt.colorbar(im3, ax=ax6)
        cbar3.set_label('Correlation', fontsize=10)

        plt.suptitle('Overall Monthly Climate Correlations - All Tree-Ring Sites', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()

        output_file = os.path.join(output_path, 'figures', 'seasonality', 'overall_seasonality.png')
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved combined: {output_file}")
        plt.close()
        gc.collect()
        
        # Save individual plots
        print("\nSaving individual seasonality plots...")
        
        # Individual Plot 1: Temperature line plot
        fig1 = plt.figure(figsize=(10, 6))
        for i, site_name in enumerate(site_names):
            plt.plot(months, all_temp_corrs[i], 'o-', linewidth=1.5, markersize=5, label=site_name, alpha=0.6)
        plt.plot(months, avg_temp_corrs, 'o-', linewidth=3, markersize=7, color='black', label='Mean', zorder=10)
        plt.fill_between(months, avg_temp_corrs - std_temp_corrs, avg_temp_corrs + std_temp_corrs, color='black', alpha=0.15, label='Std dev')
        plt.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
        plt.ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
        plt.xlabel('Month', fontsize=12, fontweight='bold')
        plt.title('Temperature Seasonality - All Sites', fontsize=14, fontweight='bold')
        plt.xticks(months, month_names)
        plt.ylim(-1, 1)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=9, loc='best', ncol=2)
        plt.tight_layout()
        output_file1 = os.path.join(output_path, 'figures', 'seasonality', 'overall_temp_lines.png')
        plt.savefig(output_file1, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_file1}")
        plt.close()
        
        # Individual Plot 2: Precipitation line plot
        fig2 = plt.figure(figsize=(10, 6))
        for i, site_name in enumerate(site_names):
            plt.plot(months, all_precip_corrs[i], 'o-', linewidth=1.5, markersize=5, label=site_name, alpha=0.6)
        plt.plot(months, avg_precip_corrs, 'o-', linewidth=3, markersize=7, color='black', label='Mean', zorder=10)
        plt.fill_between(months, avg_precip_corrs - std_precip_corrs, avg_precip_corrs + std_precip_corrs, color='black', alpha=0.15, label='Std dev')
        plt.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
        plt.ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
        plt.xlabel('Month', fontsize=12, fontweight='bold')
        plt.title('Precipitation Seasonality - All Sites', fontsize=14, fontweight='bold')
        plt.xticks(months, month_names)
        plt.ylim(-1, 1)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=9, loc='best', ncol=2)
        plt.tight_layout()
        output_file2 = os.path.join(output_path, 'figures', 'seasonality', 'overall_precip_lines.png')
        plt.savefig(output_file2, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_file2}")
        plt.close()
        
        # Individual Plot 3: Pressure line plot
        fig3 = plt.figure(figsize=(10, 6))
        for i, site_name in enumerate(site_names):
            plt.plot(months, all_pres_corrs[i], 'o-', linewidth=1.5, markersize=5, label=site_name, alpha=0.6)
        plt.plot(months, avg_pres_corrs, 'o-', linewidth=3, markersize=7, color='black', label='Mean', zorder=10)
        plt.fill_between(months, avg_pres_corrs - std_pres_corrs, avg_pres_corrs + std_pres_corrs, color='black', alpha=0.15, label='Std dev')
        plt.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
        plt.ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
        plt.xlabel('Month', fontsize=12, fontweight='bold')
        plt.title('Sea Level Pressure Seasonality - All Sites', fontsize=14, fontweight='bold')
        plt.xticks(months, month_names)
        plt.ylim(-1, 1)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=9, loc='best', ncol=2)
        plt.tight_layout()
        output_file3 = os.path.join(output_path, 'figures', 'seasonality', 'overall_pressure_lines.png')
        plt.savefig(output_file3, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_file3}")
        plt.close()
        
        # Individual Plot 4: Temperature heatmap
        fig4 = plt.figure(figsize=(10, 6))
        im1 = plt.imshow(all_temp_corrs, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
        plt.yticks(range(len(site_names)), site_names, fontsize=9)
        plt.xticks(range(12), month_names)
        plt.xlabel('Month', fontsize=12, fontweight='bold')
        plt.ylabel('Site', fontsize=12, fontweight='bold')
        plt.title('Temperature Seasonality Heatmap', fontsize=14, fontweight='bold')
        cbar1 = plt.colorbar(im1)
        cbar1.set_label('Correlation', fontsize=10)
        plt.tight_layout()
        output_file4 = os.path.join(output_path, 'figures', 'seasonality', 'overall_temp_heatmap.png')
        plt.savefig(output_file4, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_file4}")
        plt.close()
        
        # Individual Plot 5: Precipitation heatmap
        fig5 = plt.figure(figsize=(10, 6))
        im2 = plt.imshow(all_precip_corrs, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
        plt.yticks(range(len(site_names)), site_names, fontsize=9)
        plt.xticks(range(12), month_names)
        plt.xlabel('Month', fontsize=12, fontweight='bold')
        plt.ylabel('Site', fontsize=12, fontweight='bold')
        plt.title('Precipitation Seasonality Heatmap', fontsize=14, fontweight='bold')
        cbar2 = plt.colorbar(im2)
        cbar2.set_label('Correlation', fontsize=10)
        plt.tight_layout()
        output_file5 = os.path.join(output_path, 'figures', 'seasonality', 'overall_precip_heatmap.png')
        plt.savefig(output_file5, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_file5}")
        plt.close()
        
        # Individual Plot 6: Pressure heatmap
        fig6 = plt.figure(figsize=(10, 6))
        im3 = plt.imshow(all_pres_corrs, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
        plt.yticks(range(len(site_names)), site_names, fontsize=9)
        plt.xticks(range(12), month_names)
        plt.xlabel('Month', fontsize=12, fontweight='bold')
        plt.ylabel('Site', fontsize=12, fontweight='bold')
        plt.title('Sea Level Pressure Seasonality Heatmap', fontsize=14, fontweight='bold')
        cbar3 = plt.colorbar(im3)
        cbar3.set_label('Correlation', fontsize=10)
        plt.tight_layout()
        output_file6 = os.path.join(output_path, 'figures', 'seasonality', 'overall_pressure_heatmap.png')
        plt.savefig(output_file6, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_file6}")
        plt.close()
        
        gc.collect()
        
    except Exception as e:
        print(f"Error creating overall seasonality plot: {e}")
        import traceback
        traceback.print_exc()

def compute_correlation_maps(reanalysis_data, tree_ring_data, output_path):
    """Compute correlation between tree ring data and reanalysis variables."""
    print("\n" + "="*60)
    print("CORRELATION ANALYSIS: TREE RING vs REANALYSIS")
    print("="*60)
    
    # Define sites to analyze
    target_sites = {
        'N-TREND': ['SFIN', 'JAEM', 'FORF', 'TAT', 'TYR', 'SCOT', 'TAA'],
        'wang2022': ['L105_MXD_RSFi_ratio', 'L20_MXD_RSFi_ratio', 'L135_MXD_RSFi_ratio', 'Quex_MXD_RSFi_ratio']
    }
    
    # Get site locations
    site_locations = get_site_locations()
    
    # Store all correlation maps for computing overall average
    all_corr_temp = []
    all_corr_precip = []
    all_corr_pres = []
    
    try:
        # Extract data from reanalysis
        air_data = reanalysis_data['air']
        precip_data = reanalysis_data['precip']
        pres_data = reanalysis_data['pres']
        time_data = reanalysis_data['time']
        lats = reanalysis_data['lats']
        lons = reanalysis_data['lons']
        
        # Convert time to years (vectorized)
        years_all = time_data.year.values if hasattr(time_data, 'year') else np.array([t.year for t in time_data])
        
        # Compute annual means using vectorized operations
        print("\nComputing annual means for reanalysis data...")
        unique_years = np.unique(years_all)
        
        # Create boolean masks for each year (faster than loop)
        year_indices = {year: years_all == year for year in unique_years}
        
        air_annual = np.array([np.nanmean(air_data[year_indices[year]], axis=0) for year in unique_years])
        precip_annual = np.array([np.nanmean(precip_data[year_indices[year]], axis=0) for year in unique_years])
        pres_annual = np.array([np.nanmean(pres_data[year_indices[year]], axis=0) for year in unique_years])
        
        print(f"Reanalysis time range: {unique_years.min()} to {unique_years.max()}")
        
        # Extract tree ring data for target sites
        tree_indices = []
        
        # Process N-TREND2015 data
        if 'N-TREND2015_Sheet1' in tree_ring_data:
            df = tree_ring_data['N-TREND2015_Sheet1']
            print(f"\nProcessing N-TREND2015 data...")
            print(f"Available columns: {df.columns.tolist()[:20]}...")  # Show first 20 columns
            
            # Identify year column (usually first column or named 'year')
            year_col = df.columns[0]  # First column is typically year
            
            # Filter for target sites - columns should match site names
            available_sites = [col for col in target_sites['N-TREND'] if col in df.columns]
            print(f"Found N-TREND sites: {available_sites}")
            
            for site in available_sites:
                tree_indices.append({
                    'name': f'N-TREND_{site}',
                    'year_col': year_col,
                    'data_col': site,
                    'df': df
                })
        
        # Process wang2022 Chronologies data
        if 'wang2022_Chronologies' in tree_ring_data:
            df = tree_ring_data['wang2022_Chronologies']
            print(f"\nProcessing wang2022 Chronologies data...")
            print(f"Available columns: {df.columns.tolist()}")
            
            # For wang2022, need to find year column
            year_col = None
            for col in df.columns:
                if 'year' in str(col).lower():
                    year_col = col
                    break
            if year_col is None:
                year_col = df.columns[0]  # Fallback to first column
            
            # Filter for target sites
            available_sites = [col for col in target_sites['wang2022'] if col in df.columns]
            print(f"Found wang2022 sites: {available_sites}")
            
            for site in available_sites:
                tree_indices.append({
                    'name': f'wang2022_{site}',
                    'year_col': year_col,
                    'data_col': site,
                    'df': df
                })
        
        # Create correlation maps for each tree ring dataset
        for tree_info in tree_indices:
            name = tree_info['name']
            df = tree_info['df']
            year_col = tree_info['year_col']
            data_col = tree_info['data_col']
            
            # Get tree ring chronology for this site
            tree_chrono = df[data_col].values
            
            # Align with reanalysis years
            years = df[year_col].values
            year_min = int(unique_years.min())
            year_max = int(unique_years.max())
            valid_mask = (years >= year_min) & (years <= year_max) & ~np.isnan(tree_chrono)
            
            if valid_mask.sum() > 10:  # Need at least 10 years for correlation
                tree_chrono_aligned = tree_chrono[valid_mask]
                years_aligned = years[valid_mask]
                
                # Get corresponding reanalysis data
                year_indices = np.searchsorted(unique_years, years_aligned)
                air_aligned = air_annual[year_indices]
                precip_aligned = precip_annual[year_indices]
                pres_aligned = pres_annual[year_indices]
                
                print(f"\n{name}:")
                print(f"  Aligned years: {years_aligned.min()} to {years_aligned.max()} ({len(years_aligned)} years)")
                
                # Compute correlations efficiently - vectorized
                try:
                    # Vectorized correlation computation
                    def compute_spatial_correlations(climate_data, tree_data):
                        """Compute correlations between tree ring data and climate data at all grid points."""
                        n_lat, n_lon = climate_data.shape[1], climate_data.shape[2]
                        corr_map = np.full((n_lat, n_lon), np.nan)
                        pval_map = np.full((n_lat, n_lon), np.nan)
                        
                        # Reshape climate data for vectorized operations
                        climate_reshaped = climate_data.reshape(climate_data.shape[0], -1)
                        
                        # Compute correlations for all grid points at once
                        for idx in range(climate_reshaped.shape[1]):
                            series = climate_reshaped[:, idx]
                            valid = ~(np.isnan(tree_data) | np.isnan(series))
                            if valid.sum() > 5:
                                try:
                                    r, p = stats.pearsonr(tree_data[valid], series[valid])
                                    lat_idx = idx // n_lon
                                    lon_idx = idx % n_lon
                                    corr_map[lat_idx, lon_idx] = r
                                    pval_map[lat_idx, lon_idx] = p
                                except:
                                    pass
                        
                        return corr_map, pval_map
                    
                    print(f"  Computing correlations with temperature...")
                    corr_temp, pval_temp = compute_spatial_correlations(air_aligned, tree_chrono_aligned)
                    
                    print(f"  Computing correlations with precipitation...")
                    corr_precip, pval_precip = compute_spatial_correlations(precip_aligned, tree_chrono_aligned)
                    
                    print(f"  Computing correlations with sea level pressure...")
                    corr_pres, pval_pres = compute_spatial_correlations(pres_aligned, tree_chrono_aligned)
                    
                    # Store correlation maps for overall averaging
                    all_corr_temp.append(corr_temp)
                    all_corr_precip.append(corr_precip)
                    all_corr_pres.append(corr_pres)
                    
                    # Get site location for marker
                    site_key = data_col  # The column name from the dataframe
                    site_lat, site_lon, location_name = None, None, None
                    if site_key in site_locations:
                        site_lat, site_lon, location_name = site_locations[site_key]
                    
                    # Temperature correlation map
                    fig1 = plt.figure(figsize=(10, 7))
                    ax1 = fig1.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
                    im1 = ax1.contourf(lons, lats, corr_temp, 
                                       levels=np.linspace(-1, 1, 21), cmap='RdBu_r', vmin=-1, vmax=1,
                                       transform=ccrs.PlateCarree())
                    ax1.contour(lons, lats, pval_temp,
                               levels=[0.05], colors='black', linewidths=0.5, linestyles='--',
                               transform=ccrs.PlateCarree())
                    
                    # Add site location marker (dark green dot)
                    if site_lat is not None and site_lon is not None:
                        ax1.plot(site_lon, site_lat, marker='o', color='limegreen', markersize=8, 
                                transform=ccrs.PlateCarree(), zorder=10)
                    
                    # Add location name to title
                    title_suffix = f" - {location_name}" if location_name else ""
                    ax1.set_title(f'Correlation: {name} vs Temperature{title_suffix}', fontsize=14, fontweight='bold')
                    ax1.coastlines(linewidth=0.5)
                    ax1.add_feature(cfeature.BORDERS, linewidth=0.5, alpha=0.5)
                    ax1.gridlines(draw_labels=True, linewidth=0.5, alpha=0.3)
                    cbar1 = plt.colorbar(im1, ax=ax1, orientation='vertical', pad=0.05, shrink=0.8)
                    cbar1.set_label('Correlation Coefficient', fontsize=11)
                    
                    plt.tight_layout()
                    filename1 = f"correlation_map_{name.replace('/', '_').replace(' ', '_')}_temperature.png"
                    output_file1 = os.path.join(output_path, 'figures', 'correlations', filename1)
                    plt.savefig(output_file1, dpi=150, bbox_inches='tight')
                    print(f"  Saved: {output_file1}")
                    plt.close()
                    gc.collect()
                    
                    # Precipitation correlation map
                    fig2 = plt.figure(figsize=(10, 7))
                    ax2 = fig2.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
                    im2 = ax2.contourf(lons, lats, corr_precip,
                                       levels=np.linspace(-1, 1, 21), cmap='RdBu_r', vmin=-1, vmax=1,
                                       transform=ccrs.PlateCarree())
                    ax2.contour(lons, lats, pval_precip,
                               levels=[0.05], colors='black', linewidths=0.5, linestyles='--',
                               transform=ccrs.PlateCarree())
                    
                    # Add site location marker (dark green dot)
                    if site_lat is not None and site_lon is not None:
                        ax2.plot(site_lon, site_lat, marker='o', color='limegreen', markersize=8, 
                                transform=ccrs.PlateCarree(), zorder=10)
                    
                    # Add location name to title
                    title_suffix = f" - {location_name}" if location_name else ""
                    ax2.set_title(f'Correlation: {name} vs Precipitation{title_suffix}', fontsize=14, fontweight='bold')
                    ax2.coastlines(linewidth=0.5)
                    ax2.add_feature(cfeature.BORDERS, linewidth=0.5, alpha=0.5)
                    ax2.gridlines(draw_labels=True, linewidth=0.5, alpha=0.3)
                    cbar2 = plt.colorbar(im2, ax=ax2, orientation='vertical', pad=0.05, shrink=0.8)
                    cbar2.set_label('Correlation Coefficient', fontsize=11)
                    
                    plt.tight_layout()
                    filename2 = f"correlation_map_{name.replace('/', '_').replace(' ', '_')}_precipitation.png"
                    output_file2 = os.path.join(output_path, 'figures', 'correlations', filename2)
                    plt.savefig(output_file2, dpi=150, bbox_inches='tight')
                    print(f"  Saved: {output_file2}")
                    plt.close()
                    gc.collect()
                    
                    # Sea Level Pressure correlation map
                    fig3 = plt.figure(figsize=(10, 7))
                    ax3 = fig3.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
                    im3 = ax3.contourf(lons, lats, corr_pres,
                                       levels=np.linspace(-1, 1, 21), cmap='RdBu_r', vmin=-1, vmax=1,
                                       transform=ccrs.PlateCarree())
                    ax3.contour(lons, lats, pval_pres,
                               levels=[0.05], colors='black', linewidths=0.5, linestyles='--',
                               transform=ccrs.PlateCarree())
                    
                    # Add site location marker (dark green dot)
                    if site_lat is not None and site_lon is not None:
                        ax3.plot(site_lon, site_lat, marker='o', color='limegreen', markersize=8, 
                                transform=ccrs.PlateCarree(), zorder=10)
                    
                    # Add location name to title
                    title_suffix = f" - {location_name}" if location_name else ""
                    ax3.set_title(f'Correlation: {name} vs Sea Level Pressure{title_suffix}', fontsize=14, fontweight='bold')
                    ax3.coastlines(linewidth=0.5)
                    ax3.add_feature(cfeature.BORDERS, linewidth=0.5, alpha=0.5)
                    ax3.gridlines(draw_labels=True, linewidth=0.5, alpha=0.3)
                    cbar3 = plt.colorbar(im3, ax=ax3, orientation='vertical', pad=0.05, shrink=0.8)
                    cbar3.set_label('Correlation Coefficient', fontsize=11)
                    
                    plt.tight_layout()
                    filename3 = f"correlation_map_{name.replace('/', '_').replace(' ', '_')}_pressure.png"
                    output_file3 = os.path.join(output_path, 'figures', 'correlations', filename3)
                    plt.savefig(output_file3, dpi=150, bbox_inches='tight')
                    print(f"  Saved: {output_file3}")
                    plt.close()
                    gc.collect()
                    
                except Exception as e:
                    print(f"  Error computing correlations: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print(f"Not enough overlapping years for {name}")
        
        # Compute and save overall average correlation coefficients
        if all_corr_temp:
            print("\n" + "="*60)
            print("OVERALL AVERAGE CORRELATION COEFFICIENTS")
            print("="*60)
            
            # Compute spatial average across all correlation maps (including sign)
            avg_temp = np.nanmean([np.nanmean(corr) for corr in all_corr_temp])
            avg_precip = np.nanmean([np.nanmean(corr) for corr in all_corr_precip])
            avg_pres = np.nanmean([np.nanmean(corr) for corr in all_corr_pres])
            
            # Compute overall total average (across all three variables)
            overall_avg = np.nanmean([avg_temp, avg_precip, avg_pres])
            
            print(f"\nAverage correlation coefficients (including sign):")
            print(f"  Temperature:    {avg_temp:.4f}")
            print(f"  Precipitation:  {avg_precip:.4f}")
            print(f"  Pressure:       {avg_pres:.4f}")
            print(f"\n  Overall Total Average: {overall_avg:.4f}")
            
            # Save to file
            results_file = os.path.join(output_path, 'data', 'correlation_map_averages.csv')
            results_df = pd.DataFrame({
                'Variable': ['Temperature', 'Precipitation', 'Pressure', 'Overall Total'],
                'Average_Correlation': [avg_temp, avg_precip, avg_pres, overall_avg]
            })
            results_df.to_csv(results_file, index=False)
            print(f"\nSaved average correlations to: {results_file}")
                
    except Exception as e:
        print(f"Error in correlation analysis: {e}")
        import traceback
        traceback.print_exc()

def display_reanalysis_information(base_path):
    """Display formatted information about the reanalysis datasets."""
    print("\n" + "="*70)
    print(" " * 20 + "REANALYSIS DATA INFORMATION")
    print("="*70)
    
    print("\n📊 Dataset: 20th Century Reanalysis Version 3 (20CRv3)")
    print("-" * 70)
    
    # Get file paths
    air_file = f"{base_path}/20th_Cent_Rean_v3/air.2m.mon.mean_v3.nc"
    precip_file = f"{base_path}/20th_Cent_Rean_v3/apcp.mon.mean_v3.nc"
    pres_file = f"{base_path}/20th_Cent_Rean_v3/pres.sfc.mon.mean_v3.nc"
    
    # Open datasets briefly to get metadata
    air_ds = Dataset(air_file)
    precip_ds = Dataset(precip_file)
    pres_ds = Dataset(pres_file)
    
    # Get dimensions
    time_air = netCDF4.num2date(air_ds['time'][:], air_ds['time'].units)
    lats = air_ds['lat'][:]
    lons = air_ds['lon'][:]
    
    print("\n🌡️  VARIABLES:")
    print("   1. Air Temperature (2m)")
    print(f"      • Variable name: 'air'")
    print(f"      • Units: {air_ds['air'].units}")
    print(f"      • Dimensions: {air_ds['air'].shape} (time × lat × lon)")
    
    print("\n   2. Precipitation")
    print(f"      • Variable name: 'apcp'")
    print(f"      • Units: {precip_ds['apcp'].units}")
    print(f"      • Dimensions: {precip_ds['apcp'].shape} (time × lat × lon)")
    
    print("\n   3. Surface Pressure")
    print(f"      • Variable name: 'pres'")
    print(f"      • Units: {pres_ds['pres'].units}")
    print(f"      • Dimensions: {pres_ds['pres'].shape} (time × lat × lon)")
    
    print("\n🌍 SPATIAL COVERAGE:")
    print(f"   • Latitude range:  {lats.min():>6.1f}° to {lats.max():>6.1f}° ({len(lats)} grid points)")
    print(f"   • Longitude range: {lons.min():>6.1f}° to {lons.max():>6.1f}° ({len(lons)} grid points)")
    print(f"   • Spatial resolution: ~2° × 2°")
    
    print("\n📅 TEMPORAL COVERAGE:")
    print(f"   • Start date: {time_air[0].strftime('%B %Y')}")
    print(f"   • End date:   {time_air[-1].strftime('%B %Y')}")
    print(f"   • Total time steps: {len(time_air)} months")
    print(f"   • Temporal resolution: Monthly mean values")
    
    years_covered = (time_air[-1].year - time_air[0].year) + 1
    print(f"   • Period covered: {years_covered} years ({time_air[0].year}-{time_air[-1].year})")
    
    # Close datasets
    air_ds.close()
    precip_ds.close()
    pres_ds.close()
    
    print("\n" + "="*70 + "\n")

def main():
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Display reanalysis information first
    display_reanalysis_information(base_path)
    
    # Display site information
    display_site_information()
    
    # Create output directories
    print("Setting up output directories...")
    output_path = create_output_directories(base_path)
    print(f"Output base directory: {output_path}\n")
    
    # Load data
    reanalysis_data = load_reanalysis_data(base_path)
    tree_ring_data = load_tree_ring_data(base_path)
    
    # Plot site locations and data timeline first
    plot_site_locations(output_path)
    plot_data_timeline(tree_ring_data, output_path)
    
    # Analyze seasonality of tree-ring data
    analyze_tree_ring_seasonality(reanalysis_data, tree_ring_data, output_path)
    
    # Analyze lagged seasonality (18 months before tree ring year)
    analyze_tree_ring_seasonality_lagged(reanalysis_data, tree_ring_data, output_path)
    
    # Create overall seasonality plot
    create_overall_seasonality_plot(reanalysis_data, tree_ring_data, output_path)
    
    # Compute correlation maps for specified sites
    compute_correlation_maps(reanalysis_data, tree_ring_data, output_path)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()

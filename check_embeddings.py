"""
Check and compare embeddings in different directories
Verify dimensions and timestamps
"""

import os
from pathlib import Path
import h5py
import numpy as np
import time
from datetime import datetime

def check_embeddings_directory(dir_path):
    """Check embeddings in a directory for dimensions and timestamps"""
    dir_path = Path(dir_path)
    if not dir_path.exists():
        print(f"Directory {dir_path} does not exist!")
        return None
    
    embeddings_info = {}
    total_size = 0
    
    # Expected embedding types and their required dimensions
    expected_types = {
        'clip_features': 512,
        'face_embeddings': 512,
        'body_embeddings': 512,
        'text_embeddings': 512
    }
    
    # Check each embedding type directory
    for embed_type, required_dim in expected_types.items():
        embed_dir = dir_path / embed_type
        if embed_dir.exists():
            print(f"\nChecking {embed_type}...")
            files = list(embed_dir.glob("*"))
            total_files = len(files)
            print(f"Found {total_files} files")
            
            if total_files > 0:
                embeddings_info[embed_type] = {
                    'total_files': total_files,
                    'dimensions': None,
                    'size_mb': 0,
                    'timestamp': datetime.fromtimestamp(os.path.getmtime(files[0]))
                }
                
                try:
                    # Check first file for dimensions
                    sample_path = files[0]
                    if sample_path.suffix == '.npy':
                        data = np.load(sample_path)
                    else:  # Assume h5
                        with h5py.File(sample_path, 'r') as f:
                            key = list(f.keys())[0]
                            data = f[key][()]
                    
                    dim = data.shape[-1]
                    embeddings_info[embed_type]['dimensions'] = dim
                    embeddings_info[embed_type]['size_mb'] = sum(
                        os.path.getsize(f) for f in files
                    ) / (1024 * 1024)
                    
                    if dim != required_dim:
                        print(f"⚠️  {embed_type} has dimension {dim}, needs projection to {required_dim}")
                    else:
                        print(f"✅ {embed_type} has correct dimension {dim}")
                        
                except Exception as e:
                    print(f"Error reading {embed_type}: {str(e)}")
                
                total_size += embeddings_info[embed_type]['size_mb']
            else:
                print(f"⚠️  No files found in {embed_type}")
        else:
            print(f"⚠️  Missing {embed_type} directory")
            for file_path in list(embed_dir.glob("*"))[:5]:
                try:
                    with h5py.File(file_path, 'r') as f:
                        # Check all datasets in the file
                        for key in f.keys():
                            data_shape = f[key].shape
                            embedding_type = file_path.stem  # filename without extension
                            
                            if embedding_type not in embeddings_info:
                                embeddings_info[embedding_type] = {}
                            
                            embeddings_info[embedding_type].update({
                                'dimensions': data_shape[-1],  # Last dimension is embedding size
                                'timestamp': datetime.fromtimestamp(os.path.getmtime(file_path)),
                                'size_mb': os.path.getsize(file_path) / (1024 * 1024),
                                'num_samples': data_shape[0] if len(data_shape) > 1 else 1
                            })
                            total_size += embeddings_info[embedding_type]['size_mb']
                            
                            print(f"Found {embedding_type}: {data_shape} (dim={data_shape[-1]})")
                        
                except Exception as e:
                    print(f"Error reading {file_path}: {str(e)}")
            
    return embeddings_info, total_size

def compare_directories():
    """Compare embeddings between data/processed and deep_fashion_data/processed"""
    
    dirs = {
        'data_processed': Path('data/processed'),
        'deep_fashion_processed': Path('data/deep_fashion_data/processed/validated_embeddings')
    }
    
    print("\n🔍 Checking embeddings directories...")
    
    results = {}
    for dir_name, dir_path in dirs.items():
        print(f"\nChecking {dir_path}...")
        if dir_path.exists():
            info, total_size = check_embeddings_directory(dir_path)
            if info:
                results[dir_name] = {
                    'info': info,
                    'total_size': total_size
                }
                
                print(f"Found {len(info)} embedding files")
                print(f"Total size: {total_size:.2f} MB")
                
                # Check dimensions
                incorrect_dims = [name for name, data in info.items() 
                               if data['dimensions'] != 512]
                if incorrect_dims:
                    print("\n⚠️ Files with incorrect dimensions (should be 512):")
                    for name in incorrect_dims:
                        print(f"  - {name}: {info[name]['dimensions']} dimensions")
        else:
            print(f"Directory does not exist!")
            
    if len(results) == 2:
        # Compare timestamps
        data_proc_latest = max(results['data_processed']['info'].items(), 
                             key=lambda x: x[1]['timestamp'])
        deep_fashion_latest = max(results['deep_fashion_processed']['info'].items(),
                                key=lambda x: x[1]['timestamp'])
        
        print("\n⏰ Latest modifications:")
        print(f"data/processed: {data_proc_latest[0]} at {data_proc_latest[1]['timestamp']}")
        print(f"deep_fashion_data/processed: {deep_fashion_latest[0]} at {deep_fashion_latest[1]['timestamp']}")
        
        # Determine which directory is newer
        if data_proc_latest[1]['timestamp'] > deep_fashion_latest[1]['timestamp']:
            print("\n✨ data/processed contains newer embeddings")
            stale_dir = 'deep_fashion_data/processed'
        else:
            print("\n✨ deep_fashion_data/processed contains newer embeddings")
            stale_dir = 'data/processed'
            
        print(f"\n❌ {stale_dir} contains stale embeddings and should be deleted")
        
        return stale_dir
    
    return None

def delete_stale_embeddings(stale_dir):
    """Delete the stale embeddings directory"""
    import shutil
    
    stale_path = Path(stale_dir)
    if stale_path.exists():
        print(f"\n🗑️  Deleting stale embeddings from {stale_dir}...")
        try:
            shutil.rmtree(stale_path)
            print("✅ Deleted successfully!")
        except Exception as e:
            print(f"❌ Error deleting directory: {str(e)}")
    else:
        print(f"\nDirectory {stale_dir} does not exist!")

def main():
    print("=" * 80)
    print("Embedding Directory Check")
    print("=" * 80)
    
    stale_dir = compare_directories()
    
    if stale_dir:
        response = input(f"\nDo you want to delete the stale embeddings in {stale_dir}? (y/n): ")
        if response.lower() == 'y':
            delete_stale_embeddings(stale_dir)
        else:
            print("\nNo files were deleted.")
    
if __name__ == "__main__":
    main()

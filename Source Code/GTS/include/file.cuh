// File operations
// Created on 24-01-05

#pragma once
#include <cuda_runtime_api.h>
#include <device_launch_parameters.h>
#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <fstream>
#include <stdio.h>
#include "config.cuh"
using namespace std;
#define M 109

// Split the line
void split(const string str, vector<string> &res, const char pattern)
{
	istringstream is(str);
	string temp;
	while (getline(is, temp, pattern))
		res.push_back(temp);
	return;
}
// Load data file (*** 这是更新后的函数 ***)
// 此版本用于读取 .fvecs 格式的二进制文件
void load_fvecs(char *file, int *&data_info, short *&data_d, char *&data_s, int *&size_s)
{
	// 1. 为 data_info 分配内存 (维度, 数据点总数, 距离类型)
	cudaMallocManaged((void **)&data_info, 3 * sizeof(int));

	// 2. 设置距离类型Dis
	data_info[2] = 2;

	// 3. 以二进制模式打开文件
	ifstream in(file, ios::binary);
	if (!in.is_open())
	{
		std::cout << "open file error" << std::endl;
		exit(-1);
	}

	cout << "Loading data file (binary format)..." << endl;

	int dim;
	// 4. 读取第一个整数，即维度 (dim)
	in.read((char*)&dim, sizeof(int));
	if (in.gcount() != sizeof(int)) {
		std::cout << "Error reading dimension or empty file" << std::endl;
		in.close();
		exit(-1);
	}

	data_info[0] = dim; // 维度 (例如 SIFT 为 128)

	// 5. 根据文件总大小计算向量总数 (n)
	in.seekg(0, ios::end);
	long long fsize = in.tellg();
	in.seekg(0, ios::beg); //
	
	// 注意：根据 config.cuh, 'short' 被定义为 'float' (sizeof=4)
	long long vector_size_bytes = sizeof(int) + (long long)dim * sizeof(short); 
	std::cout << "Vector size in bytes (including dimension integer): " << vector_size_bytes << std::endl;
	int n = static_cast<int>(fsize / vector_size_bytes);

	if (fsize % vector_size_bytes != 0) {
         std::cout << "Warning: File size is not an exact multiple of vector size. File might be corrupt." << std::endl;
    }

	data_info[1] = n; // 数据点总数

	cout << "Dataset loaded: " << n << " points, " << dim << " dimensions." << endl;

	// 6. 为 data_d (short* 实际上是 float*) 分配内存
	cudaMallocManaged((void **)&data_d, (long long)n * dim * sizeof(short));

	// 7. SIFT 是数值数据，不需要 data_s 和 size_s
	data_s = NULL;
	size_s = NULL;

	// 8. 循环读取所有向量
	for (int i = 0; i < n; i++) {
		// 读取并忽略每个向量开头的维度整数 (4 字节)
		in.ignore(sizeof(int)); 
		
		// 读取 'dim' 个浮点数 ('short' 类型)
		in.read((char*)(data_d + (long long)i * dim), (long long)dim * sizeof(short));

		if (in.gcount() != (long long)dim * sizeof(short)) {
             std::cout << "Error reading vector data for index " << i << std::endl;
             break;
        }
		// // --- 您要添加的调试代码在这里 ---
        // // 仅打印前3个向量，每个向量的前5个维度，以避免刷屏
        // if (i  > 999995 && i < 1000000) 
        // {
        //     std::cout << "DEBUG: Vector " << i << " [";
        //     for (int j = 0; j < 128; j++)
        //     {
        //         // 因为 config.cuh 生效，data_d 在此文件中就是 float*
        //         // (long long)i * dim + j 是访问第i个向量的第j维
        //         std::cout << data_d[(long long)i * dim + j] << ", ";
        //     }
        //     std::cout << " ... ]" << std::endl;
        // }
	}

	
	in.close();
}

// Load data file
void load(char *file, int *&data_info, short *&data_d, char *&data_s, int *&size_s)
{
	ifstream in(file);
	if (!in.is_open())
	{
		std::cout << "open file error" << std::endl;
		exit(-1);
	}

	cout << "Loading data file..." << endl;

	string line;
	int i = 0;
	int j = 0;
	vector<string> res;

	cudaMallocManaged((void **)&data_info, 3 * sizeof(int));

	// Load the file
	while (getline(in, line))
	{
		if (i == 0)
		{ // Load the first line
			split(line, res, ' ');
			for (auto r : res)
			{
				stringstream ss(r);
				int number;
				ss >> number;

				if (j == 0)
					data_info[j] = number;
				if (j == 1)
					data_info[j] = number;
				if (j == 2)
					data_info[j] = number;

				j++;
			}

			// Allocate memory
			if (data_info[2] != 6)
			{
				cudaMallocManaged((void **)&data_d, data_info[1] * data_info[0] * sizeof(short));
			}
			else
			{
				cudaMallocManaged((void **)&data_s, data_info[1] * M * sizeof(char));
				cudaMallocManaged((void **)&size_s, data_info[1] * sizeof(int));
			}
		}
		else
		{ // Load data
			if (data_info[2] != 6)
			{ // float
				split(line, res, ' ');
				for (auto r : res)
				{
					stringstream ss(r);
					float number;
					ss >> number;
					*(data_d + (i - 1) * data_info[0] + j) = number;
					j++;
				}
			}
			else
			{ // string
				const char *temp = line.data();
				memcpy(data_s + (i - 1) * M, temp, strlen(temp));
				size_s[i - 1] = strlen(temp);
			}
		}

		res.clear();
		j = 0;
		i++;
	}

	in.close();
}

// Load query file
void loadQuery(char *file, int *&qid, int &qnum)
{
	ifstream in(file);
	if (!in.is_open())
	{
		std::cout << "open file error" << std::endl;
		exit(-1);
	}

	cout << "Loading query file..." << endl;

	string line;
	int i = 0;

	// load the file
	while (getline(in, line))
	{
		if (i == 0)
		{ // load the first line
			stringstream ss(line);
			int number;
			ss >> number;

			cudaMallocManaged((void **)&qid, number * sizeof(int));
			qnum = number;
		}
		else
		{ // load query id
			stringstream ss(line);
			int number;
			ss >> number;

			qid[i - 1] = number;
		}

		i++;
	}

	in.close();
}

// Save result file for knn
void saveK(char *filenamer, char *filenamed, int *res_id, float *dis, int k, int qnum)
{
	FILE *resr = fopen(filenamer, "w");
	FILE *resd = fopen(filenamed, "w");

	for (unsigned i = 0; i < qnum; i++)
	{
		for (unsigned j = 0; j < k; j++)
		{
			fprintf(resr, "%d ", res_id[i * k + j]);
			fflush(resr);
			fprintf(resd, "%f ", dis[i * k + j]);
			fflush(resd);
		}
		fprintf(resr, "\n");
		fflush(resr);
		fprintf(resd, "\n");
		fflush(resd);
	}
	fclose(resr);
	fclose(resd);
}

// Save result file for rnn
void saveR(char *filenamer, char *filenamed, int *res_id, float *dis, int *qresult_count, int *qresult_count_prefix, int qnum)
{
	FILE *resr = fopen(filenamer, "a");
	FILE *resd = fopen(filenamed, "a");

	for (unsigned i = 0; i < qnum; i++)
	{
		for (unsigned j = qresult_count_prefix[i]; j < qresult_count_prefix[i] + qresult_count[i]; j++)
		{
			fprintf(resr, "%d ", res_id[j]);
			fflush(resr);
			fprintf(resd, "%f ", dis[j]);
			fflush(resd);
		}
		fprintf(resr, "\n");
		fflush(resr);
		fprintf(resd, "\n");
		fflush(resd);
	}
	fclose(resr);
	fclose(resd);
}

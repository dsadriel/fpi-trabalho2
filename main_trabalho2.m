%% INF01046 - Trabalho Prático 2: Visão Computacional
% Tarefa 1: Reconstrução de vídeos em 3D (cálculo de profundidade)
% Tarefa 2: Detecção de Cantos (Harris) e Vetores de Movimento
%
% Dataset: KITTI Raw (2011_09_26_drive_0046) - Par estéreo colorido (image_02 / image_03)
% Compatível com MATLAB no Windows, macOS e Linux.

clear; close all; clc;

%% ========================================================================
%  1. CONFIGURAÇÃO DE CAMINHOS E PARÂMETROS
%  ========================================================================
raizProjeto = fileparts(mfilename('fullpath'));
if isempty(raizProjeto)
    raizProjeto = pwd;
end
addpath(fullfile(raizProjeto, 'src'));

dirDados  = fullfile(raizProjeto, 'data');
dirDrive  = fullfile(dirDados, '2011_09_28_drive_0016');
dirEsq    = fullfile(dirDrive, 'image_02', 'data');
dirDir    = fullfile(dirDrive, 'image_03', 'data');
arqCalib  = fullfile(dirDrive, 'calib_cam_to_cam.txt');
if ~isfile(arqCalib)
    arqCalib = fullfile(dirDados, 'calib_cam_to_cam.txt');
end
dirSaida  = fullfile(raizProjeto, 'resultados');

if ~isfolder(dirSaida)
    mkdir(dirSaida);
end

% Flags para escolher quais tarefas executar
executarTarefa1 = true;
executarTarefa2 = true;

% Lista de quadros disponíveis (0000000000.png .. 0000000124.png)
arqsEsq = dir(fullfile(dirEsq, '*.png'));
arqsDir = dir(fullfile(dirDir, '*.png'));
[~, ordE] = sort({arqsEsq.name}); arqsEsq = arqsEsq(ordE);
[~, ordD] = sort({arqsDir.name}); arqsDir = arqsDir(ordD);
numQuadros = min(numel(arqsEsq), numel(arqsDir));
if numQuadros == 0
    error('Nenhuma imagem PNG encontrada em %s', dirEsq);
end
fprintf('Total de pares estéreo coloridos encontrados: %d quadros.\n', numQuadros);

% --- Parâmetros da Tarefa 1 (Estéreo e Reconstrução 3D) ---
% Dica: para um teste rápido antes de gerar o vídeo completo, use 1:20.
quadrosTarefa1  = 1:numQuadros;
escalaStereo    = 0.5;   % 0.5 (621x188, rápido) ou 1.0 (1242x375, resolução total)
tamJanelaStereo = 7;     % Tamanho da janela SAD (ímpar: 3, 5, 7, 9)
dMaxBase        = 128;   % Disparidade máxima na resolução original (1242x375)
usarLRC         = true;  % Verificação de consistência Esquerda-Direita
limiarLRC       = 2;     % Tolerância LRC em pixels
zMinMapa        = 3.0;   % Profundidade mínima (m) -> preto no mapa de profundidade
zMaxMapa        = 50.0;  % Profundidade máxima (m) -> branco no mapa de profundidade
fpsVideo        = 10;    % Taxa de quadros do dataset KITTI (~10 Hz)

% --- Parâmetros da Tarefa 2 (Harris e Movimento) ---
quadroInicial4  = 1;     % 4 quadros sequenciais exibidos: quadroInicial4 .. +3 (t=0,1,2,3)
optsHarris.k          = 0.04;
optsHarris.sigma      = 1.5;
optsHarris.limiarRel  = 0.008;
optsHarris.raioNMS    = 6;
optsHarris.maxCantos  = 250;
optsHarris.margem     = 18;

optsRastreio.raioPatch  = 7;    % Janela 15x15 RGB
optsRastreio.raioBusca  = 55;   % Raio máximo de deslocamento entre quadros (px)
optsRastreio.limiarZNCC = 0.78; % Correlação cruzada normalizada mínima

%% ========================================================================
%  2. LEITURA DA CALIBRAÇÃO E VERIFICAÇÃO DA RETIFICAÇÃO
%  ========================================================================
calib = ler_calibracao_kitti(arqCalib);

imgEsq0 = imread(fullfile(dirEsq, arqsEsq(1).name));
imgDir0 = imread(fullfile(dirDir, arqsDir(1).name));

verificar_retificacao(imgEsq0, imgDir0, calib, ...
    fullfile(dirSaida, 'fig_retificacao_epipolar.png'));

%% ========================================================================
%  3. TAREFA 1: RECONSTRUÇÃO DE VÍDEOS EM 3D (CÁLCULO DA PROFUNDIDADE)
%  ========================================================================
if executarTarefa1
    fprintf('\n========================================================\n');
    fprintf('INICIANDO TAREFA 1: Reconstrução 3D e Mapa de Profundidade\n');
    fprintf('========================================================\n');

    % Ajusta intrínsecos conforme a escala escolhida
    calibEsc.fx       = calib.fx * escalaStereo;
    calibEsc.fy       = calib.fy * escalaStereo;
    calibEsc.cx       = calib.cx * escalaStereo;
    calibEsc.cy       = calib.cy * escalaStereo;
    calibEsc.baseline = calib.baseline;
    dMax = max(16, round(dMaxBase * escalaStereo));

    % --- 3.1 Comparação de tamanhos de janela (3x3 vs 7x7 vs 11x11) no quadro 1 ---
    fprintf('Gerando comparação de janelas SAD (3x3, 7x7, 11x11) no quadro 1...\n');
    imgE0_esc = redimensionar_compat(imgEsq0, escalaStereo);
    imgD0_esc = redimensionar_compat(imgDir0, escalaStereo);

    janelasTeste = [3, 7, 11];
    figComp = figure('Name', 'Comparação de Janelas SAD (Profundidade Frontal)', ...
                     'Color', 'w', 'Position', [80, 80, 1100, 720]);
    for idxJ = 1:numel(janelasTeste)
        wJ = janelasTeste(idxJ);
        tJ = tic;
        dTest = calcular_disparidade_sad(imgE0_esc, imgD0_esc, wJ, dMax, usarLRC, limiarLRC);
        [~, mapaTest] = calcular_profundidade_e_mapa(dTest, calibEsc.fx, calibEsc.baseline, zMinMapa, zMaxMapa);
        dtJ = toc(tJ);

        subplot(3, 1, idxJ);
        imshow(mapaTest);
        title(sprintf('Mapa de Profundidade Frontal — Janela SAD %dx%d (tempo: %.2f s) | Mais claro = mais profundo', ...
            wJ, wJ, dtJ));
    end
    exportgraphics(figComp, fullfile(dirSaida, 'fig_comparacao_janelas_3_7_11.png'), 'Resolution', 150);

    % --- 3.2 Processamento da sequência e geração dos vídeos ---
    [vwProf, arqProf] = criar_video_writer(fullfile(dirSaida, 'mapa_profundidade_frontal'), fpsVideo);
    [vw3D, arq3D]     = criar_video_writer(fullfile(dirSaida, 'reconstrucao_3d_45graus'), fpsVideo);
    open(vwProf);
    open(vw3D);

    fig3D = figure('Name', 'Reconstrução 3D - Vista a 45 graus', ...
                   'Position', [120, 120, 960, 540], 'Color', [0.08, 0.08, 0.10]);

    opts3D.passo    = 2;
    opts3D.zMin     = zMinMapa;
    opts3D.zMax     = 40.0;
    opts3D.azimute  = 45;
    opts3D.elevacao = 18;
    opts3D.tamPonto = 8;

    tInicioT1 = tic;
    nProc = numel(quadrosTarefa1);
    for idx = 1:nProc
        q = quadrosTarefa1(idx);
        imgE = imread(fullfile(dirEsq, arqsEsq(q).name));
        imgD = imread(fullfile(dirDir, arqsDir(q).name));

        imgE_esc = redimensionar_compat(imgE, escalaStereo);
        imgD_esc = redimensionar_compat(imgD, escalaStereo);

        dispMap = calcular_disparidade_sad(imgE_esc, imgD_esc, tamJanelaStereo, dMax, usarLRC, limiarLRC);
        [profM, mapaCinza] = calcular_profundidade_e_mapa(dispMap, calibEsc.fx, calibEsc.baseline, zMinMapa, zMaxMapa);

        % Grava quadro no vídeo do mapa de profundidade frontal (tons de cinza)
        writeVideo(vwProf, repmat(mapaCinza, [1, 1, 3]));

        % Renderiza e grava quadro no vídeo 3D a 45 graus
        opts3D.titulo = sprintf('Reconstrução 3D (Vista a 45°) — Quadro %d/%d', q - 1, numQuadros - 1);
        quadro3D = renderizar_quadro_3d(fig3D, imgE_esc, profM, calibEsc, opts3D);
        writeVideo(vw3D, quadro3D);

        % Salva figuras de exemplo do primeiro quadro processado
        if idx == 1
            figProf = figure('Name', 'Mapa de Profundidade Frontal (Quadro 0)', ...
                             'Color', 'w', 'Position', [100, 100, 1100, 560]);
            subplot(2, 1, 1);
            imshow(imgE_esc);
            title(sprintf('Vista Frontal Original (image\\_02 — Quadro %d)', q - 1));

            subplot(2, 1, 2);
            imshow(mapaCinza);
            colormap(gca, gray(256));
            cb = colorbar;
            cb.Ticks = [0, 128, 255];
            cb.TickLabels = {sprintf('%.0f m (perto)', zMinMapa), ...
                             sprintf('%.0f m', (zMinMapa + zMaxMapa)/2), ...
                             sprintf('%.0f m (longe)', zMaxMapa)};
            title(sprintf('Mapa de Profundidade em Tons de Cinza (Janela %dx%d | Mais profundo = mais claro)', ...
                tamJanelaStereo, tamJanelaStereo));
            exportgraphics(figProf, fullfile(dirSaida, 'fig_profundidade_frontal_q0.png'), 'Resolution', 150);

            imwrite(quadro3D, fullfile(dirSaida, 'fig_reconstrucao_3d_45graus_q0.png'));
        end

        if mod(idx, 10) == 0 || idx == nProc
            fprintf('  [Tarefa 1] Quadro %d/%d concluído (%.1f s decorridos)\n', idx, nProc, toc(tInicioT1));
        end
    end

    close(vwProf);
    close(vw3D);
    fprintf('Vídeos da Tarefa 1 salvos em:\n  - %s\n  - %s\n', arqProf, arq3D);
end

%% ========================================================================
%  4. TAREFA 2: DETECÇÃO DE CANTOS (HARRIS) E VETORES DE MOVIMENTO
%  ========================================================================
if executarTarefa2
    fprintf('\n========================================================\n');
    fprintf('INICIANDO TAREFA 2: Detector de Harris e Rastreamento\n');
    fprintf('========================================================\n');

    % --- 4.1 Parte 2a: Detectar cantos de Harris em TODOS os quadros ---
    todosCantos = cell(numQuadros, 1);
    contagemCantos = zeros(numQuadros, 1);

    tInicioH = tic;
    for q = 1:numQuadros
        img = imread(fullfile(dirEsq, arqsEsq(q).name));
        cantos = detectar_cantos_harris(img, optsHarris);
        todosCantos{q} = cantos;
        contagemCantos(q) = size(cantos, 1);

        if mod(q, 25) == 0 || q == numQuadros
            fprintf('  [Harris] Quadro %d/%d processado (%d cantos)\n', q, numQuadros, contagemCantos(q));
        end
    end
    fprintf('Detecção de Harris concluída em %.2f s (média: %.1f cantos/quadro).\n', ...
        toc(tInicioH), mean(contagemCantos));

    % Valida índice dos 4 quadros sequenciais
    if quadroInicial4 + 3 > numQuadros
        error('quadroInicial4=%d excede o número total de quadros (%d).', quadroInicial4, numQuadros);
    end
    idx4 = quadroInicial4:(quadroInicial4 + 3); % t = 0, 1, 2, 3
    imgs4 = cell(4, 1);
    for k = 1:4
        imgs4{k} = imread(fullfile(dirEsq, arqsEsq(idx4(k)).name));
    end

    % Exibe os cantos como PONTOS VERMELHOS nos 4 quadros sequenciais
    figHarris4 = figure('Name', 'Tarefa 2a: Cantos de Harris (4 Quadros Sequenciais)', ...
                        'Color', 'w', 'Position', [60, 60, 1280, 620]);
    for k = 1:4
        q = idx4(k);
        c = todosCantos{q};
        subplot(2, 2, k);
        imshow(imgs4{k});
        hold on;
        plot(c(:, 1), c(:, 2), 'r.', 'MarkerSize', 10);
        hold off;
        title(sprintf('Instante t = %d (Quadro %d) — %d cantos de Harris', ...
            k - 1, q - 1, size(c, 1)), 'FontSize', 10);
    end
    exportgraphics(figHarris4, fullfile(dirSaida, 'fig_harris_4_quadros.png'), 'Resolution', 150);

    % --- 4.2 Parte 2b: Correspondência e Vetores de Movimento (t = 0, 1, 2) ---
    figMov = figure('Name', 'Tarefa 2b: Vetores de Movimento dos Cantos (t = 0, 1, 2)', ...
                    'Color', 'w', 'Position', [80, 40, 1200, 820]);

    fprintf('\n--- Estatísticas de Movimento dos Cantos (t -> t+1) ---\n');
    for t = 0:2
        imgA = imgs4{t + 1};
        imgB = imgs4{t + 2};
        cA   = todosCantos{idx4(t + 1)};
        cB   = todosCantos{idx4(t + 2)};

        corresp = rastrear_cantos(imgA, cA, imgB, cB, optsRastreio);
        mags = hypot(corresp.dx, corresp.dy);

        fprintf('t = %d -> t = %d (Quadro %d -> %d): %d correspondências | ', ...
            t, t + 1, idx4(t + 1) - 1, idx4(t + 2) - 1, numel(corresp.dx));
        if ~isempty(mags)
            fprintf('deslocamento médio = %.2f px, máx = %.2f px, ZNCC médio = %.3f\n', ...
                mean(mags), max(mags), mean(corresp.score));
        else
            fprintf('nenhuma correspondência encontrada.\n');
        end

        % Subplot no mosaico 3x1
        figure(figMov);
        subplot(3, 1, t + 1);
        imshow(imgA);
        hold on;
        plot(corresp.x1, corresp.y1, 'r.', 'MarkerSize', 7);
        quiver(corresp.x1, corresp.y1, corresp.dx, corresp.dy, 0, ...
               'Color', 'g', 'LineWidth', 1.5, 'MaxHeadSize', 0.5);
        hold off;
        title(sprintf('Movimento dos cantos: t = %d \\rightarrow t = %d (%d correspondências | setas verdes = deslocamento real em px)', ...
            t, t + 1, numel(corresp.dx)), 'FontSize', 10);

        % Salva também imagem individual em alta resolução para o relatório/slides
        figInd = figure('Visible', 'off', 'Color', 'w', 'Position', [100, 100, 1242, 420]);
        imshow(imgA);
        hold on;
        plot(corresp.x1, corresp.y1, 'r.', 'MarkerSize', 8);
        quiver(corresp.x1, corresp.y1, corresp.dx, corresp.dy, 0, ...
               'Color', 'g', 'LineWidth', 1.6, 'MaxHeadSize', 0.5);
        hold off;
        title(sprintf('Vetores de Movimento dos Cantos — Instante t = %d \\rightarrow t = %d (%d pares)', ...
            t, t + 1, numel(corresp.dx)), 'FontSize', 11);
        exportgraphics(figInd, fullfile(dirSaida, sprintf('fig_movimento_t%d.png', t)), 'Resolution', 150);
        close(figInd);
    end

    exportgraphics(figMov, fullfile(dirSaida, 'fig_movimento_cantos_t0_t1_t2.png'), 'Resolution', 150);
    fprintf('\nFiguras da Tarefa 2 salvas em: %s\n', dirSaida);
end

fprintf('\n=== Execução concluída! Todos os resultados estão em: %s ===\n', dirSaida);

%% ========================================================================
%  FUNÇÕES AUXILIARES LOCAIS
%  ========================================================================
function out = redimensionar_compat(img, escala)
    if escala == 1.0
        out = img;
    elseif exist('imresize', 'file') == 2
        out = imresize(img, escala, 'bilinear');
    else
        passo = max(1, round(1 / escala));
        out = img(1:passo:end, 1:passo:end, :);
    end
end

function [vw, caminhoFinal] = criar_video_writer(caminhoBase, fps)
    try
        caminhoFinal = [caminhoBase, '.mp4'];
        vw = VideoWriter(caminhoFinal, 'MPEG-4');
        vw.Quality = 90;
    catch
        caminhoFinal = [caminhoBase, '.avi'];
        vw = VideoWriter(caminhoFinal, 'Motion JPEG AVI');
        vw.Quality = 90;
    end
    vw.FrameRate = fps;
end

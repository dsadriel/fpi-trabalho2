function quadroRGB = renderizar_quadro_3d(figHandle, imgCor, profundidadeM, calibEscala, opts)
% RENDERIZAR_QUADRO_3D Renderiza a cena reconstruída em 3D vista a 45 graus com cores reais.
%
% Entradas:
%   figHandle     - Handle da figura MATLAB onde renderizar
%   imgCor        - Imagem colorida da vista esquerda (uint8 RGB)
%   profundidadeM - Matriz de profundidade Z em metros
%   calibEscala   - Struct com fx, fy, cx, cy ajustados à escala atual
%   opts          - Struct opcional com campos:
%                   .passo       (subamostragem de pixels para fluidez, padrão: 2)
%                   .zMin        (profundidade mínima em metros, padrão: 2.5)
%                   .zMax        (profundidade máxima em metros, padrão: 40)
%                   .azimute     (ângulo de visualização em graus, padrão: 45)
%                   .elevacao    (ângulo de elevação em graus, padrão: 18)
%                   .tamPonto    (tamanho do marcador no scatter3, padrão: 6)
%                   .titulo      (título do gráfico)
%
% Saída:
%   quadroRGB     - Imagem capturada da figura (RGB uint8) para gravar em vídeo

    if nargin < 5, opts = struct(); end
    passo    = get_opt(opts, 'passo', 2);
    zMin     = get_opt(opts, 'zMin', 2.5);
    zMax     = get_opt(opts, 'zMax', 40.0);
    azimute  = get_opt(opts, 'azimute', 45);
    elevacao = get_opt(opts, 'elevacao', 18);
    tamPonto = get_opt(opts, 'tamPonto', 6);
    titulo   = get_opt(opts, 'titulo', 'Reconstrução 3D (Vista a 45°)');

    [H, W, ~] = size(imgCor);
    [U, V] = meshgrid(1:passo:W, 1:passo:H);

    Z = double(profundidadeM(1:passo:H, 1:passo:W));
    R = double(imgCor(1:passo:H, 1:passo:W, 1)) / 255.0;
    G = double(imgCor(1:passo:H, 1:passo:W, 2)) / 255.0;
    B = double(imgCor(1:passo:H, 1:passo:W, 3)) / 255.0;

    % Retroprojeção pinhole para coordenadas 3D da câmera (em metros)
    % X_cam: direita, Y_cam: baixo, Z_cam: frente
    X_cam = (U - calibEscala.cx) .* Z / calibEscala.fx;
    Y_cam = (V - calibEscala.cy) .* Z / calibEscala.fy;

    % Filtra pontos fora do intervalo de profundidade de interesse (ex.: céu infinito)
    val = isfinite(Z) & (Z >= zMin) & (Z <= zMax) & (Y_cam >= -10) & (Y_cam <= 3.5);

    % Mapeamento para eixos do MATLAB (altura no eixo Z vertical para cima):
    % eixo X = lateral (X_cam), eixo Y = profundidade (Z_cam), eixo Z = altura (-Y_cam)
    Xp = X_cam(val);
    Yp = Z(val);
    Zp = -Y_cam(val);
    cores = [R(val), G(val), B(val)];

    set(0, 'CurrentFigure', figHandle);
    clf(figHandle);
    ax = axes('Parent', figHandle);

    scatter3(ax, Xp, Yp, Zp, tamPonto, cores, 'filled');
    grid(ax, 'on');
    axis(ax, 'equal');

    % Limites fixos entre quadros para evitar saltos de câmera no vídeo
    xlim(ax, [-15, 15]);
    ylim(ax, [0, zMax]);
    zlim(ax, [-3, 10]);

    % Vista a 45 graus em relação ao eixo frontal (azimute = 45°, elevação = 18°)
    view(ax, azimute, elevacao);

    xlabel(ax, 'X lateral (m)');
    ylabel(ax, 'Profundidade Z (m)');
    zlabel(ax, 'Altura (m)');
    title(ax, titulo, 'FontSize', 11);

    set(ax, 'Color', [0.12, 0.12, 0.14], 'XColor', 'w', 'YColor', 'w', 'ZColor', 'w');
    set(figHandle, 'Color', [0.08, 0.08, 0.10]);
    ax.Title.Color = 'w';

    drawnow;
    frameStruct = getframe(figHandle);
    quadroRGB = frameStruct.cdata;
end

function v = get_opt(s, campo, padrao)
    if isfield(s, campo) && ~isempty(s.(campo))
        v = s.(campo);
    else
        v = padrao;
    end
end
